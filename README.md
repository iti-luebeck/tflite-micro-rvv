`tflite-micro/tensorflow/lite/micro/kernels/riscv_vector`
	- files that are to be used for optimization  
	- must have the same name as the original files

`tflite-micro/tensorflow/lite/micro/tools/make/targets/riscv_isa_musl_rv64imafdcv_makefile.inc`

		# Set the optimized kernel directory for RISC-V vector extensions
		OPTIMIZED_KERNEL_DIR := riscv_vector
	
		# Enable RISC-V vector extension
		RISCV_EXTRA_CFLAGS += \
			  -D__riscv_vector

---
Customized the convolution layer - conv.cc

`tflite-micro/tensorflow/lite/kernels/internal/reference/integer_ops/conv.h`
##### Original Code:

```c++
for (int in_channel = 0; in_channel < filter_input_depth; ++in_channel) {
	int32_t input_val = input_data[
		Offset(input_shape,
			   batch,
			   in_y,
			   in_x,
			   in_channel + group * filter_input_depth)];
			   
    int32_t filter_val = filter_data[
	    Offset(filter_shape,
			   out_channel,
			   filter_y,
			   filter_x,
			   in_channel)];
			   
    // Accumulate with 32 bits accumulator.
    // In the nudging process during model quantization, we force
    // real value of 0.0 be represented by a quantized value. This
    // guarantees that the input_offset is a int8_t, even though
    // it is represented using int32_t. int32_t += int8_t *
    // (int8_t - int8_t) so the highest value we can get from each
    // accumulation is [-127, 127] * ([-128, 127] -
    // [-128, 127]), which is [-32512, 32512]. log2(32512)
    // = 14.98, which means we can accumulate at least 2^16
    // multiplications without overflow. The accumulator is
    // applied to a filter so the accumulation logic will hold as
    // long as the filter size (filter_y * filter_x * in_channel)
    // does not exceed 2^16, which is the case in all the models
    // we have seen so far.
    // TODO(b/174275578): Add a check to make sure the
    // accumulator depth is smaller than 2^16.
								     // r = s(q - Z)
    acc += filter_val * (input_val + input_offset);
}
```

##### Simplifyed:

	For each element in the channel:
		Take an element from the input
		Take one element from the filter
		Multiply them
		Add the result to the total result

---

##### Vectorized Code:
https://github.com/riscvarchive/riscv-v-spec/blob/master/v-spec.adoc
https://github.com/riscv-non-isa/rvv-intrinsic-doc/blob/main/doc/rvv-intrinsic-spec.adoc
https://github.com/riscv-non-isa/rvv-intrinsic-doc/blob/main/doc/rvv-intrinsic-examples.adoc
```c++
const int8_t* input_offset_ptr = input_data + 
                  Offset(input_shape,
		                 batch,
		                 in_y,
		                 in_x,
		                 group * filter_input_depth);

const int8_t* filter_offset_ptr = filter_data + 
                  Offset(filter_shape,
	                     out_channel,
	                     filter_y,
	                     filter_x, 0);

size_t vl;
for (int in_channel_idx = 0;
	 in_channel_idx < filter_input_depth;
	 in_channel_idx += vl) {
	 
    // Set vector length
    vl = __riscv_vsetvl_e8m1(filter_input_depth - in_channel_idx);
                
    // Load bytes from memory into the vector register
    vint8m1_t input_val = __riscv_vle8_v_i8m1(input_offset_ptr, vl);
    vint8m1_t filter_val = __riscv_vle8_v_i8m1(filter_offset_ptr, vl);
                
    // Add input offset to input values
							    // Add scalar value to each vector element 
    vint16m2_t input_offset_v = __riscv_vadd_vx_i16m2(
									// Convert 8-bit to 16-bit values (widening)
								    __riscv_vwcvt_x_x_v_i16m2(input_val, vl), 
														      input_offset, vl
								);
                
    // Widen filter values to int16_t
							   // Convert 8-bit to 16-bit values (widening)   
    vint16m2_t filter_values = __riscv_vwcvt_x_x_v_i16m2(filter_val, vl);
                
    // Multiply and accumulate
                        // Multiply two vectors (16→32 bits)  
    vint32m4_t result = __riscv_vwmul_vv_i32m4(input_offset_v,
											   filter_values, vl);
						 // Sum all elements of a vector 					   
    vint32m1_t reduced = __riscv_vredsum_vs_i32m4_i32m1(
								result,
								// Initialize vector with scalar value (acc)
								__riscv_vmv_v_x_i32m1(0, 1),
								vl
						);
                
    // Extract the result and add to accumulator
           // Extract first element as scalar "Scalar move instruction"
    acc += __riscv_vmv_x_s_i32m1_i32(reduced);
                
    // Update pointers
    input_offset_ptr += vl;
    filter_offset_ptr += vl;
}
```

- `___riscv_vsetvl_e8m1(length)`: Setzt die Vektorlänge basierend auf der verfügbaren Hardware und der angeforderten Länge. Gibt die tatsächliche Anzahl von Elementen zurück, die in jeder Iteration verarbeitet werden  
- `___riscv_vle8_v_i8m1(ptr, vl)`: Vektorladen - lädt `vl` 8-Bit-Ganzzahlen aus dem Speicher, beginnend bei `ptr`, in ein Vektorregister  
- `___riscv_vwcvt_x_x_v_i16m2(val, vl)`: Widening Conversion - konvertiert einen Vektor von 8-Bit-Ganzzahlen in 16-Bit-Ganzzahlen, was größere Zwischenergebnisse ohne Überlauf ermöglicht.  
- `___riscv_vadd_vx_i16m2(vec, scalar, vl)`: Vektor-Skalar-Addition - addiert einen skalaren Wert zu jedem Element des Vektors  
- `___riscv_vwmul_vv_i32m4(vec1, vec2, vl)`: Verbreiterung der Vektor-Vektor-Multiplikation - multipliziert zwei Vektoren mit 16-Bit-Werten und erzeugt 32-Bit-Ergebnisse, um einen Überlauf zu vermeiden  
- `___riscv_vredsum_vs_i32m4_i32m1(vec, acc, vl)`: Vektorreduktionssumme - addiert alle Elemente eines Vektors und speichert das Ergebnis in einem Skalar. Dies summiert effektiv alle multiplizierten Werte auf  
- `___riscv_vmv_v_x_i32m1(val, vl)`: Skalar in Vektor verschieben - initialisiert einen Vektor mit einem skalaren Wert (wird verwendet, um den Akkumulator zu initialisieren)  
- `__riscv_vmv_x_s_i32m1_i32(vec)`: Scalar move instruction - extrahiert das erste Element eines Vektorregisters

##### Simplifyed:

	For groups of elements in the channel:
		Take several elements from the input at the same time
		Take several elements from the filter at the same time
		Multiply them at the same time
		Add all results to the total result
 
---

##### Example:

- `batch = 0`  
- `in_y = 5`, `in_x = 10` (position in the input image)  
- `out_channel = 7` (output channel)  
- `filter_y = 1`, `filter_x = 2` (position in the filter)  
- `group = 1` (group number)  
- `filter_input_depth = 3` (number of input channels per filter)  
- `input_offset = 5` (offset for quantization)  
- `acc = 0` at the beginning (accumulator)

- input_data = [10, 20, 30, 40, 50, 60, 70, 80]  
- filter_data = [2, 3, 1, 4, 5, 2, 3, 1]

`tflite-micro/tensorflow/lite/kernels/internal/runtime_shape.h`

	inline int Offset(const RuntimeShape& shape, int i0, int i1, int i2, int i3) 
	{
	const int* dims_data = reinterpret_cast<const int*>(shape.DimsData());
	...
	return ((i0 * dims_data[1] + i1) * dims_data[2] + i2) * dims_data[3] + i3;
	}

- `dims_data[1]` = height of the input image  
- `dims_data[2]` = width of the input image  
- `dims_data[3]` = number of input channels (RGB (3))

- input_shape: [1, 32, 32, 3] (1 batch, 32x32 image, 3 channels)  
- filter_shape: [16, 3, 3, 3] (16 filters, 3x3 kernel, 3 channels per filter)

`Offset(input_shape, batch, in_y, in_x, in_channel + group * filter_input_depth)`
```
Offset = ((0 * 32 + 5) * 32 + 10) * 3 + (in_channel + 1 * 3)
       = (5 * 32 + 10) * 3 + in_channel + 3
       = 170 * 3 + in_channel + 3
       = 510 + in_channel + 3
       = 513 + in_channel
```
input_val = input_data[513] = 10 (assumed from the input_data)
```
Offset = ((7 * 3 + 1) * 3 + 2) * 3 + in_channel
	   = (22 * 3 + 2) * 3 + in_channel
	   = 68 * 3 + in_channel
	   = 204 + in_channel
```
filter_val = filter_data[204] = 2

###### Iterations for original Code:
```
acc += filter_val * (input_val + input_offset)

1. acc += 2 * (10 + 5) = 2 * 15 = 30 (acc = 0 + 30 = 30)
2. acc += 3 * (20 + 5) = 3 * 25 = 75 (acc = 30 + 75 = 105)
3. acc += 1 * (30 + 5) = 1 * 35 = 35 (acc = 105 + 35 = 140)
```
###### Iterations for vectorized Code:
```
vl = 3 // example for RGB (Image Classification)

input_val = 
	[input_data[513], input_data[514], input_data[515]]
	= [10, 20, 30]
	
filter_val = 
	[filter_data[204], filter_data[205], filter_data[206]]
    = [2, 3, 1]

input_offset_v = input_val + input_offset
			   = [10+5, 20+5, 30+5, 40+5]
			   = [15, 25, 35, 45]

filter_values = [2, 3, 1] // widen to int16_t 

result = [15*2, 25*3, 35*1] = [30, 75, 35]

reduced = 30 + 75 + 35 = 140

acc += 140  (acc = 0 + 140 = 140)

input_offset_ptr += 3
filter_offset_ptr += 3
in_channel_idx += 3
```

### Output:
```
mlperf_riscv_image_classification_riscv_isa_musl_rv64imafdcv.elf

m-timestamp-mode-performance
m-lap-us-2338399638
RISC-V Vector extensions detected
m-init-done
m-ready
infer 50 10
m-warmup-start-10
m-warmup-done
m-infer-start-50
m-lap-us-2343219243
m-lap-us-2345954568
m-infer-done
m-results-[0.992,0.000,0.004,0.000,0.000,0.000,0.000,0.000,0.000,0.000]
m-cycles-count-4373465506
m-instret-count-3117567615
m-cycles-count-per-infer-87469310.12
m-cycles-per-instructions-1.40
m-runtime-us-2735325
m-runtime-sec-2.735325
m-latency-us-54706.50
m-latency-sec-0.054706
m-throughput-IPS-18.28
m-ready
```