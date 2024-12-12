/* Copyright 2020 The MLPerf Authors. All Rights Reserved.
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at
    http://www.apache.org/licenses/LICENSE-2.0
Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/
/// \file
/// \brief Main function to run benchmark on device.

#include "api/submitter_implemented.h"
#include "api/internally_implemented.h"
#include <cstdlib>
#include <cstdio>
#include <cstring>

int main(int argc, char *argv[]) {
    if (argc < 2) {
        printf("Fehler: Keine Bilddatei angegeben. Bitte geben Sie den Pfad zu einer Datei an.\n");
        printf("Beispiel: spike pk mlperf_tiny_riscv samples/<sample_file>.bin\n");
        return 1;
    }

    const char* input_file = argv[1];

    // Lade Bilddatei in den globalen Puffer
    th_load_input_data(input_file);

    ee_benchmark_initialize();

    // Befehle aus der Datei commands.txt verarbeiten
    FILE *fp = fopen("commands.txt", "r");
    if (fp) {
        char line[256];
        printf("Befehle aus commands.txt werden verarbeitet...\n");
        while (fgets(line, sizeof(line), fp)) {
            char *newline = strchr(line, '\n');
            if (newline) {
                *newline = '\0';
            }
            ee_serial_command_parser_callback(line);
        }
        fclose(fp);
    } else {
        printf("Warnung: commands.txt konnte nicht geöffnet werden.\n");
    }

    while (1) {
        int c = th_getchar();
        ee_serial_callback(c);
    }

    return 0;
}

