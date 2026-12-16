#include <bits/stdc++.h>
using namespace std;
int main() {
  int n;
  cin >> n;
  long long largest = LLONG_MIN, second = LLONG_MIN;
  while (n--) {
    long long value;
    cin >> value;
    if (value >= largest) {
      second = largest;
      largest = value;
    } else if (value > second) {
      second = value;
    }
  }
  cout << largest + second << '\n';
}
