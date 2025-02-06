import sys
import numpy as np
from PIL import Image

def conv_pic2header(input_file, output_file):
    try:
        # Bild öffnen
        img = Image.open(input_file)

        # Bilddaten in ein NumPy-Array umwandeln
        data = np.array(img, dtype=np.uint8)

        # Array in 1D konvertieren (Zeilenfolge)
        data = data.flatten()

        # Header-Datei schreiben
        with open(output_file, 'w') as f:
            f.write("#ifndef EMBEDDED_INPUT_H_\n#define EMBEDDED_INPUT_H_\n\n")
            f.write("const uint8_t embedded_input_data[] = {\n")

            # Daten zeilenweise schreiben
            for i, byte in enumerate(data):
                if i % 12 == 0:
                    f.write("    ")
                f.write(f"0x{byte:02X}, ")
                if (i + 1) % 12 == 0:
                    f.write("\n")

            f.write("};\n\n")
            f.write(f"const size_t embedded_input_size = {len(data)};\n\n")
            f.write("#endif  // EMBEDDED_INPUT_H_\n")

        print(f"Erfolgreich: {input_file} -> {output_file}")
    except Exception as e:
        print(f"Fehler: {e}")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Verwendung: python3 conv_pic2header.py <Eingabedatei.png/jpg> <Ausgabedatei.h>")
        sys.exit(1)

    input_file = sys.argv[1]
    output_file = sys.argv[2]
    conv_pic2header(input_file, output_file)

