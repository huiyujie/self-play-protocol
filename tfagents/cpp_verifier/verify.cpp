#include <iostream>
#include <states.h>
#include <argparser.h>

int main(int argc, char *argv[]) {
  argp_parse(&argp_t, argc, argv, 0, 0, nullptr);
  std::cout << "Protocol: " << protocol << std::endl;
  State state = State(protocol);
}