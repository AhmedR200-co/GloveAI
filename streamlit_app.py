# -*- coding: utf-8 -*-
"""
Streamlit demo for GloveAI — smart glove gesture recognition.

Run locally:   streamlit run streamlit_app.py
Fully functional: the trained model (glove_model_ai.pkl) is committed, so the
5 flex-sensor sliders drive a real RandomForest prediction.
"""
import streamlit as st

import glove

st.set_page_config(page_title="GloveAI — Demo", page_icon="🧤", layout="wide")

st.title("🧤 GloveAI — Smart Glove Gesture Recognition")
st.caption("5 flex sensors (ADC 0–1023) → gesture · RandomForest classifier")

model, meta = None, {}
try:
    model, meta = glove.load_model()
except SystemExit as exc:
    st.error(str(exc))
except Exception as exc:
    st.error(f"Could not load the model: {exc}")

st.sidebar.header("Sensor readings")
vals = [st.sidebar.slider(name, glove.ADC_MIN, glove.ADC_MAX, 512, step=1)
        for name in glove.SENSORS]

if model is not None:
    cols = st.columns([1, 2])
    with cols[0]:
        if st.button("Predict gesture", type="primary"):
            label, proba = glove.predict_one(model, [float(v) for v in vals])
            st.subheader(f"→ **{label}**")
            if proba is not None:
                st.progress(float(proba), text=f"Confidence {proba * 100:.0f}%")
    with cols[1]:
        st.markdown("**Input snapshot**")
        st.dataframe(
            [{"sensor": n, "value": v} for n, v in zip(glove.SENSORS, vals)],
            use_container_width=True, hide_index=True,
        )

    with st.expander("Model info & honesty note"):
        st.json(meta)
        loo = meta.get("loo_accuracy")
        if loo is not None:
            st.write(f"Leave-one-out accuracy: **{loo * 100:.1f}%**")
            if loo < 0.8:
                st.warning("Below 80% — this is a demo model. Judge predictions with that in mind.")
else:
    st.info("Train the model first (`python glove.py train`) to enable predictions here.")
