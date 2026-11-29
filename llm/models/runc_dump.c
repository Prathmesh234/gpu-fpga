// Dump llama2.c run.c's own tokens + logits for a greedy (temperature 0) run,
// so llama2c.py can be checked against it token for token and logit for logit.
//
// Build (verify_llama2c.py does this):
//   clang -O2 -I llm/models/cache/llama2.c -o llm/models/cache/build/runc_dump \
//         llm/models/runc_dump.c -lm
// Run:
//   runc_dump model.bin tokenizer.bin "prompt" steps out.bin
// out.bin: int32 n_prompt, int32 prompt_tokens[n_prompt], then per position
//          int32 fed_token, int32 next_token, float32 logits[vocab_size].
// Unlike run.c's generate() this does not stop at BOS, so exactly `steps`
// positions are dumped.
#define TESTING
#include "run.c"

int main(int argc, char *argv[]) {
    if (argc != 6) {
        fprintf(stderr, "usage: %s model.bin tokenizer.bin prompt steps out.bin\n", argv[0]);
        return 1;
    }
    Transformer transformer;
    build_transformer(&transformer, argv[1]);
    int vocab = transformer.config.vocab_size;
    Tokenizer tokenizer;
    build_tokenizer(&tokenizer, argv[2], vocab);
    char *prompt = argv[3];
    int steps = atoi(argv[4]);
    if (steps > transformer.config.seq_len) steps = transformer.config.seq_len;

    int n_prompt = 0;
    int *prompt_tokens = malloc((strlen(prompt) + 3) * sizeof(int));
    encode(&tokenizer, prompt, 1, 0, prompt_tokens, &n_prompt);

    FILE *out = fopen(argv[5], "wb");
    if (!out) { fprintf(stderr, "cannot open %s\n", argv[5]); return 1; }
    fwrite(&n_prompt, sizeof(int), 1, out);
    fwrite(prompt_tokens, sizeof(int), n_prompt, out);
    int token = prompt_tokens[0];
    for (int pos = 0; pos < steps; pos++) {
        float *logits = forward(&transformer, token, pos);
        int next = pos < n_prompt - 1 ? prompt_tokens[pos + 1] : sample_argmax(logits, vocab);
        fwrite(&token, sizeof(int), 1, out);
        fwrite(&next, sizeof(int), 1, out);
        fwrite(logits, sizeof(float), vocab, out);
        token = next;
    }
    fclose(out);
    free(prompt_tokens);
    free_tokenizer(&tokenizer);
    free_transformer(&transformer);
    return 0;
}
