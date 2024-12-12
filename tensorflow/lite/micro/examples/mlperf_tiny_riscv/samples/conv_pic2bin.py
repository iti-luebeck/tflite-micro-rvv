import sys
import numpy as np
from PIL import Image

def conv_pic2bin(input_file, output_file):
    try:
        # Bild öffnen
        img = Image.open(input_file)

        # Bilddaten in ein NumPy-Array umwandeln
        data = np.array(img, dtype=np.uint8)

        # Array in 1D konvertieren (Zeilenfolge)
        data = data.flatten()

        # Binärdatei schreiben
        with open(output_file, 'wb') as f:
            f.write(data.tobytes())

        print(f"Erfolgreich: {input_file} -> {output_file}")
    except Exception as e:
        print(f"Fehler: {e}")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Verwendung: python3 conv_pic2bin.py <Eingabedatei.png/jpg> <Ausgabedatei.bin>")
        sys.exit(1)

    input_file = sys.argv[1]
    output_file = sys.argv[2]
    conv_pic2bin(input_file, output_file)
