-----------------------------------------------------------------------------------
1. The notebook shows the development of the final model ARGUS which is capable of classifying a video under 14 categories [13 violence, 1 normal/non-violence]:

    ['Abuse', 'Arrest', 'Arson', 'Assault', 'Burglary', 'Explosion', 'Fight', 'Normal', 'RoadAccidents', 'Robbery', 'Shooting', 'Shoplifting', 'Stealing', 'Vandalism']

   using CNNs, BiLSTMs and Attention Mechanisms.
   While experimenting with a lot of possible approaches to this objective, such as: Direct Approach (Phase Learning), LAHA Versions and CBAM-Induced Approach,
   it is highly observed for CBAM-Induced Approach lead us with the best results.
   
Therefore, the final model includes, *"CNNs + CBAM (spatial attention + channel attention) + BiLSTMs + Temporal Attention"* 
in its architecture for fulfilling the detection purpose.


The web interface can be accessed by: https://argus-drone-software-esjsh94mssippoww4cgqx8.streamlit.app

-------------------------------------------------------------------

2. A video file is also uploaded to showcase the modularity and integration scalability of the final detection model across various devices,
such as drones and web-apps. This can be viewed by clicking on "View Raw" option.

-------------------------------------------------------------------

3. Model Limitations & Research Insights
- **Limited Dataset Scale Across 14 Classes:** Training a spatio-temporal deep learning architecture (`MobileNetV2 + CBAM + BiLSTM + Temporal Attention`) across **14 classes** using **~950 total videos** (~40–100 training video clips per class) constrains cross-class generalization and leads to overfitting on subtle or underrepresented anomaly categories.
- **High Inter-Class Visual Overlap & Untrimmed Clips:** Fine-grained classes such as *Stealing*, *Burglary*, *Robbery*, and *Assault* share strong visual similarity from surveillance viewpoints alongside normal background frames, spreading softmax probabilities across related classes and motivating our `0.40` confidence-gated alert threshold to prevent false SOS alerts.
- **Future Directions:** Expanding training data across underrepresented classes, applying temporal segment proposals / Multiple Instance Learning (MIL), and leveraging pretrained video backbones (e.g., VideoMAE or TimeSformer) would significantly improve 14-class accuracy.





