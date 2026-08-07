# Deployment build: 2026-08-06-v2
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from rdkit import Chem
from rdkit.Chem import Descriptors, Draw, rdMolDescriptors


BUNDLE_PATH = Path(__file__).resolve().parent / "model" / "web_deployment_bundle.joblib"


@st.cache_resource
def load_bundle():
    bundle = joblib.load(BUNDLE_PATH)

    required = {
        "model",
        "model_name",
        "features",
        "internal_positive_class",
        "internal_negative_class",
        "web_positive_label",
        "web_negative_label",
        "ec50_threshold_mg_L",
        "ad_scaler",
        "knn_model",
        "knn_threshold",
        "mahalanobis_center",
        "mahalanobis_precision",
        "mahalanobis_threshold",
    }

    missing = required - set(bundle.keys())

    if missing:
        raise KeyError(
            "Deployment bundle is missing required keys: "
            + str(sorted(missing))
        )

    return bundle


COUNTER_IONS = {
    "[Na+]", "[K+]", "[Li+]", "[NH4+]",
    "[Mg++]", "[Ca++]",
    "[Cl-]", "[Br-]", "[I-]", "[F-]",
    "[Na]", "[K]", "[Li]", "[Mg]", "[Ca]",
}


def _flatten_first(value):
    while isinstance(value, list) and value:
        value = value[0]

    return value if isinstance(value, str) else ""


def preprocess_smiles(smiles):
    smiles = str(smiles).strip()

    if not smiles:
        raise ValueError("Please enter a SMILES string.")

    original = Chem.MolFromSmiles(smiles)

    if original is None:
        raise ValueError("Invalid SMILES.")

    if "." in smiles and any(
        part in COUNTER_IONS
        for part in smiles.split(".")
    ):
        parts = [
            part
            for part in smiles.split(".")
            if part not in COUNTER_IONS
        ]
        processed = ".".join(parts) if parts else smiles

    else:
        try:
            from dimorphite_dl import protonate_smiles

            result = protonate_smiles(
                smiles,
                ph_min=7.1,
                ph_max=7.1,
                precision=1.0,
            )

            converted = _flatten_first(result)

            if not converted:
                raise RuntimeError(
                    "Dimorphite-DL returned no protonation state."
                )

            processed = converted

        except Exception as exc:
            raise RuntimeError(
                "pH 7.1 molecular preprocessing failed: "
                + str(exc)
            )

    mol = Chem.MolFromSmiles(processed)

    if mol is None:
        raise ValueError(
            "SMILES became invalid after preprocessing."
        )

    return Chem.MolToSmiles(mol)


def calculate_descriptors(smiles):
    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        raise ValueError("Invalid processed SMILES.")

    values = {}

    for name, func in Descriptors.descList:
        try:
            values[name] = func(mol)
        except Exception:
            values[name] = np.nan

    num_f = sum(
        atom.GetSymbol() == "F"
        for atom in mol.GetAtoms()
    )

    num_c = sum(
        atom.GetSymbol() == "C"
        for atom in mol.GetAtoms()
    )

    values["NumF"] = float(num_f)
    values["NumC"] = float(num_c)
    values["F_C_ratio"] = (
        float(num_f / num_c)
        if num_c > 0
        else np.nan
    )

    formula = rdMolDescriptors.CalcMolFormula(mol)

    return values, formula


def same_class(a, b):
    try:
        return bool(a == b)
    except Exception:
        return str(a) == str(b)


def predict_smiles(smiles, bundle):
    processed = preprocess_smiles(smiles)

    descriptor_values, formula = calculate_descriptors(
        processed
    )

    features = list(bundle["features"])

    missing = [
        feature
        for feature in features
        if feature not in descriptor_values
    ]

    if missing:
        raise ValueError(
            "Missing model descriptors: "
            + str(missing)
        )

    X = pd.DataFrame(
        [
            {
                feature: descriptor_values[feature]
                for feature in features
            }
        ],
        columns=features,
    )

    X = X.apply(
        pd.to_numeric,
        errors="coerce",
    ).replace(
        [np.inf, -np.inf],
        np.nan,
    )

    if X.isna().any().any():
        bad = X.columns[
            X.isna().any()
        ].tolist()

        raise ValueError(
            "NaN or Inf found in descriptors: "
            + str(bad)
        )

    model = bundle["model"]
    raw_prediction = model.predict(X)[0]

    positive_class = bundle[
        "internal_positive_class"
    ]
    negative_class = bundle[
        "internal_negative_class"
    ]
    high_label = bundle[
        "web_positive_label"
    ]
    low_label = bundle[
        "web_negative_label"
    ]

    if same_class(raw_prediction, positive_class):
        prediction = high_label
    elif same_class(raw_prediction, negative_class):
        prediction = low_label
    else:
        raise ValueError(
            "Unknown model class: "
            + repr(raw_prediction)
        )

    probability = None

    if (
        hasattr(model, "predict_proba")
        and hasattr(model, "classes_")
    ):
        probabilities = model.predict_proba(X)[0]

        for index, cls in enumerate(model.classes_):
            if same_class(cls, positive_class):
                probability = float(probabilities[index])
                break

    decision_score = None

    if (
        probability is None
        and hasattr(model, "decision_function")
    ):
        score = model.decision_function(X)
        decision_score = float(np.ravel(score)[0])

        if (
            hasattr(model, "classes_")
            and len(model.classes_) == 2
            and same_class(
                model.classes_[0],
                positive_class,
            )
        ):
            decision_score = -decision_score

    X_scaled = bundle[
        "ad_scaler"
    ].transform(X)

    distances, _ = bundle[
        "knn_model"
    ].kneighbors(X_scaled)

    knn_distance = float(
        distances.mean(axis=1)[0]
    )
    knn_threshold = float(
        bundle["knn_threshold"]
    )
    knn_in_domain = (
        knn_distance <= knn_threshold
    )

    center = np.asarray(
        bundle["mahalanobis_center"],
        dtype=float,
    )
    precision = np.asarray(
        bundle["mahalanobis_precision"],
        dtype=float,
    )

    delta = (
        np.asarray(X_scaled[0], dtype=float)
        - center
    )

    md_squared = float(
        delta @ precision @ delta
    )

    mahalanobis_distance = float(
        np.sqrt(max(md_squared, 0.0))
    )
    mahalanobis_threshold = float(
        bundle["mahalanobis_threshold"]
    )
    mahalanobis_in_domain = (
        mahalanobis_distance
        <= mahalanobis_threshold
    )

    return {
        "processed_smiles": processed,
        "formula": formula,
        "prediction": prediction,
        "high_label": high_label,
        "probability": probability,
        "decision_score": decision_score,
        "model_name": bundle["model_name"],
        "knn_distance": knn_distance,
        "knn_threshold": knn_threshold,
        "knn_in_domain": bool(knn_in_domain),
        "mahalanobis_distance": mahalanobis_distance,
        "mahalanobis_threshold": mahalanobis_threshold,
        "mahalanobis_in_domain": bool(mahalanobis_in_domain),
        "in_domain": bool(
            knn_in_domain
            and mahalanobis_in_domain
        ),
    }


st.set_page_config(
    page_title="Algal Toxicity Predictor",
    layout="centered",
)


try:
    bundle = load_bundle()

except Exception as exc:
    st.error(
        "The prediction model could not be loaded."
    )
    st.exception(exc)
    st.stop()


st.title("Algal Toxicity Predictor")

st.write(
    "Enter a molecular SMILES to predict its algal toxicity class "
    "and determine whether the prediction is within the model "
    "applicability domain."
)

threshold = bundle[
    "ec50_threshold_mg_L"
]

with st.expander(
    "Model output definition",
    expanded=False,
):
    st.markdown(
        "**High toxicity:** EC50 <= **"
        + f"{threshold:g}"
        + " mg/L**\n\n"
        + "**Low toxicity:** EC50 > **"
        + f"{threshold:g}"
        + " mg/L**\n\n"
        + "Predictions outside the applicability domain "
        + "should be interpreted with caution."
    )

example_smiles = "O=C(O)C(F)(F)C(F)(F)C(F)(F)F"

smiles = st.text_input(
    "SMILES",
    value="",
    placeholder=example_smiles,
)

predict_clicked = st.button(
    "Predict",
    type="primary",
    use_container_width=True,
)


if predict_clicked:
    try:
        with st.spinner(
            "Calculating molecular descriptors and prediction..."
        ):
            result = predict_smiles(
                smiles,
                bundle,
            )

    except Exception as exc:
        st.error("Prediction failed.")

        with st.expander(
            "Error details"
        ):
            st.exception(exc)

        st.stop()

    st.subheader(
        "Molecular structure"
    )

    mol = Chem.MolFromSmiles(
        result["processed_smiles"]
    )

    if mol is not None:
        image = Draw.MolToImage(
            mol,
            size=(500, 350),
        )

        st.image(
            image,
            use_container_width=False,
        )

    st.caption(
        "Processed SMILES: "
        + result["processed_smiles"]
    )

    if result["formula"]:
        st.caption(
            "Molecular formula: "
            + result["formula"]
        )

    st.subheader("Prediction")

    if (
        result["prediction"]
        == result["high_label"]
    ):
        st.error(
            "**"
            + result["prediction"]
            + "**"
        )
    else:
        st.success(
            "**"
            + result["prediction"]
            + "**"
        )

    if result["probability"] is not None:
        st.metric(
            "Model-estimated probability of High toxicity",
            f"{100 * result['probability']:.1f}%",
        )

        st.caption(
            "The predicted class is determined by the classifier decision rule, "
            "not by applying a separate 50 percent probability cutoff."
        )

    elif result[
        "decision_score"
    ] is not None:
        st.metric(
            "High-toxicity decision score",
            f"{result['decision_score']:.3f}",
        )

    st.subheader(
        "Applicability domain"
    )

    if result["in_domain"]:
        st.success(
            "In domain - both AD criteria are satisfied."
        )
    else:
        st.warning(
            "Outside domain - at least one AD criterion is not satisfied."
        )

    with st.expander(
        "Technical details"
    ):
        st.write(
            "**Best model:** "
            + str(result["model_name"])
        )

        st.write(
            "**kNN AD:** "
            + (
                "In"
                if result["knn_in_domain"]
                else "Out"
            )
        )

        st.write(
            f"kNN distance = {result['knn_distance']:.4f}; "
            f"threshold = {result['knn_threshold']:.4f}"
        )

        st.write(
            "**Mahalanobis AD:** "
            + (
                "In"
                if result[
                    "mahalanobis_in_domain"
                ]
                else "Out"
            )
        )

        st.write(
            f"Mahalanobis distance = "
            f"{result['mahalanobis_distance']:.4f}; "
            f"threshold = "
            f"{result['mahalanobis_threshold']:.4f}"
        )


st.divider()

st.caption(
    "For research and screening use only."
)
