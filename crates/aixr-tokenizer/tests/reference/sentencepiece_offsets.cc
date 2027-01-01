// Independent official SentencePiece C++ reference adapter.
// Input/output one line each; offsets are UTF-8 bytes.
#include <iostream>
#include <string>
#include "sentencepiece_processor.h"

int main(int argc, char** argv) {
  if (argc != 2) return 1;
  sentencepiece::SentencePieceProcessor processor;
  if (!processor.Load(argv[1]).ok()) return 2;
  std::string line;
  while (std::getline(std::cin, line)) {
    const auto result = processor.EncodeAsImmutableProto(line);
    bool first = true;
    for (const auto& piece : result.pieces()) {
      if (!first) std::cout << ' ';
      first = false;
      std::cout << piece.id() << ':' << piece.begin() << ':' << piece.end();
    }
    std::cout << '\n';
  }
  return std::cin.bad() ? 3 : 0;
}
