import os
import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


class ConfusionMatrixFromJSON:

    def __init__(self, json_path, output_dir="./pictures/confusion_matrix/", classes=None, datetime_val=None):
        self.json_path = json_path
        self.output_dir = output_dir
        self.user_classes = classes  # <- store user classes
        self.datetime_val = datetime_val
        os.makedirs(self.output_dir, exist_ok=True)

        # Load JSON
        with open(json_path, "r") as f:
            self.data = json.load(f)

        # Metadata
        self.model_name = self.data["metadata"].get("model", "unknown_model")
        self.predictions = self.data["predictions"]

        # Determine classes
        if self.user_classes is not None:
            # Respect user-defined classes
            self.classes = list(self.user_classes)
            print(f"[INFO] Using user-defined classes: {self.classes}")
        else:
            # Detect from JSON dynamically
            self.classes = sorted(
                list({
                    p["true_class"] for p in self.predictions
                }.union({
                    p["predicted_class"] for p in self.predictions
                }))
            )
            print(f"[INFO] Detected classes from JSON: {self.classes}")

        print(f"[INFO] Loaded JSON: {json_path}")
        print(f"[INFO] Model: {self.model_name}")


    # =====================================================
    # Generate & Save Confusion Matrices
    # =====================================================
    def generate_matrices(self):

        # Extract lists
        true_labels = [p["true_class"] for p in self.predictions]
        pred_labels = [p["predicted_class"] for p in self.predictions]

        # Build confusion matrix ALWAYS using self.classes
        cm = confusion_matrix(true_labels, pred_labels, labels=self.classes)

        # -------------------------------
        # 📌 Save absolute matrix image
        # -------------------------------
        filename_abs = f"confusion_matrix_{self.model_name}_absolute_{self.datetime_val}.jpg"
        full_abs_path = os.path.join(self.output_dir, filename_abs)

        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=self.classes)
        disp.plot(cmap=plt.cm.Blues, values_format="d")
        plt.title(f"Confusion Matrix (Absolute) - {self.model_name}")
        plt.savefig(full_abs_path, dpi=300, bbox_inches="tight")
        plt.close()

        print(f"[OK] Saved absolute confusion matrix: {full_abs_path}")

        # ---------------------------------------------------
        # 📌 Percentage matrix per true-class row
        # ---------------------------------------------------
        cm_percent = np.zeros_like(cm, dtype=float)

        row_sums = cm.sum(axis=1, keepdims=True)
        for i in range(len(self.classes)):
            if row_sums[i] != 0:
                cm_percent[i] = (cm[i] / row_sums[i]) * 100

        filename_pct = f"confusion_matrix_{self.model_name}_percentage_{self.datetime_val}.jpg"
        full_pct_path = os.path.join(self.output_dir, filename_pct)

        disp_percent = ConfusionMatrixDisplay(confusion_matrix=cm_percent, display_labels=self.classes)
        disp_percent.plot(cmap=plt.cm.Blues, values_format=".2f")
        plt.title(f"Confusion Matrix (Percentages) - {self.model_name}")
        plt.savefig(full_pct_path, dpi=300, bbox_inches="tight")
        plt.close()

        print(f"[OK] Saved percentage confusion matrix: {full_pct_path}")

        return cm, cm_percent


# =====================================================
# Ejemplo de uso
# =====================================================
""" if __name__ == "__main__":

    CLASSES = ["LTE", "DVB-T", "WiFi"]

    generator = ConfusionMatrixFromJSON(
        json_path="resultados.json",
        output_dir="./pictures/matrix_confusion/",
        classes=CLASSES,
        datetime_val="20251119_190532"
    )
    cm, cm_percent = generator.generate_matrices() """
