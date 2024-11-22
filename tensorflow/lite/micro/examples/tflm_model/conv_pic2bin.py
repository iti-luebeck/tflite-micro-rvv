import argparse
from PIL import Image
import numpy as np
import os  # Für Dateinamen-Handling

def convert_image_to_bin(image_path, output_bin_path):
    # Bild laden
    img = Image.open(image_path)

    # Sicherstellen, dass das Bild in Graustufen ist
    img_gray = img.convert('L')

    # Bild als Numpy Array konvertieren
    img_array = np.array(img_gray, dtype=np.uint8)

    # Binärdatei erstellen und schreiben (rohe Byte-Werte der Graustufen)
    with open(output_bin_path, "wb") as bin_file:
        bin_file.write(img_array.flatten())

    print(f"Die Datei '{output_bin_path}' wurde erfolgreich erstellt.")

if __name__ == "__main__":
    # Argumentparser definieren
    parser = argparse.ArgumentParser(description="Konvertiere ein vorbereitetes 28x28-Bild zu einer Binärdatei.")
    parser.add_argument('input_image', type=str, help="Pfad zur Eingabebilddatei (JPEG oder PNG).")

    # Argumente parsen
    args = parser.parse_args()

    # Ausgabedatei-Pfad erstellen: Ersetze .png/.jpg/.jpeg durch .bin
    input_image = args.input_image
    base_name = os.path.splitext(os.path.basename(input_image))[0]  # Basisdateiname ohne Endung
    output_bin = f"{base_name}.bin"

    # Bild konvertieren und als Binärdatei speichern
    convert_image_to_bin(input_image, output_bin)
