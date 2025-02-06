import sys
import numpy as np
from PIL import Image

def conv_pic2header(input_file, output_file):
    try:
        # Open the image and convert to RGB (ensures 3 channels)
        img = Image.open(input_file).convert("RGB")

        # Convert image data to NumPy array (H x W x C)
        data = np.array(img, dtype=np.uint8)

        # Ensure correct dimensions (expecting 96x96x3)
        if data.shape != (96, 96, 3):
            raise ValueError(f"Unexpected image shape {data.shape}, expected (96, 96, 3)")

        # Flatten array into a 1D list
        data = data.flatten()

        # Write header file
        with open(output_file, 'w') as f:
            f.write("#ifndef EMBEDDED_INPUT_H_\n#define EMBEDDED_INPUT_H_\n\n")
            f.write("#include <cstdint>\n\n")
            f.write(f"const uint8_t embedded_input_data[{len(data)}] = {{\n")

            # Write data in a structured format (12 values per line)
            for i, byte in enumerate(np.nditer(data)):
                if i % 12 == 0:
                    f.write("    ")
                f.write(f"0x{int(byte):02X}, ")
                if (i + 1) % 12 == 0:
                    f.write("\n")

            f.write("};\n\n")
            f.write(f"const size_t embedded_input_size = {len(data)};\n\n")
            f.write("#endif  // EMBEDDED_INPUT_H_\n")

        print(f"✅ Successfully converted {input_file} → {output_file}")

    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python3 conv_pic2header.py <input.png/jpg> <output.h>")
        sys.exit(1)

    input_file = sys.argv[1]
    output_file = sys.argv[2]
    conv_pic2header(input_file, output_file)

