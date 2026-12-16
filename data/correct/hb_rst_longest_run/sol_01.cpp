#include <bits/stdc++.h>
using namespace std;
int main() {
  int t;
  cin >> t;
  int best = 0, current = 0, previous = 0;
  while (t--) {
    best = 0;
    current = 0;
    int n;
    cin >> n;
    for (int i = 0; i < n; ++i) {
      int value;
      cin >> value;
      if (i == 0 || value != previous) current = 1;
      else ++current;
      previous = value;
      if (current > best) best = current;
    }
    cout << best << '\n';
  }
}
