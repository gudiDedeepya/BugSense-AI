#include <bits/stdc++.h>
using namespace std;
int main() {
  int tests;
  cin >> tests;
  bool good = false;
  while (tests--) {
    good = true;
    int n, last;
    cin >> n >> last;
    int position = 1;
    while (position < n) {
      int value;
      cin >> value;
      good = good && (last <= value);
      last = value;
      ++position;
    }
    if (good) cout << "YES\n";
    else cout << "NO\n";
  }
}
