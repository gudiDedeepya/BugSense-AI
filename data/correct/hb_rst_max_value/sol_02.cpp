#include <bits/stdc++.h>
using namespace std;
long long maximum_value;
int main() {
  int tests;
  cin >> tests;
  while (tests--) {
    maximum_value = numeric_limits<long long>::lowest();
    int length;
    cin >> length;
    int index = 0;
    while (index < length) {
      long long value;
      cin >> value;
      maximum_value = max(maximum_value, value);
      ++index;
    }
    cout << maximum_value << '\n';
  }
}
