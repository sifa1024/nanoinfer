#include <iostream>
#include "gpt2.h"
#include "ops.h"
#include "check.h"

int main() {
    GPT2Weights w = load_weights("gpt2_124M.bin");
    std::vector<int> tokens =  read_ints("ref/tokens.bin");

    const std::vector<float> last = forward(w, tokens);
    int next_id = std::max_element(last.begin(), last.end()) - last.begin();
    std::cout << "next token: " << next_id << " (expected 1757)\n";
}