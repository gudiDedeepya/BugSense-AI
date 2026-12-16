#include <bits/stdc++.h>
using namespace std;
int main() {
  int t;
  cin >> t;
  int best = -1, length = -1, last = 0;
  for (int tc = 0; tc < t; ++tc) {
    best = 0;
    length = 0;
    int n;
    cin >> n;
    int i = 0;
    while (i < n) {
      int x;
      cin >> x;
      if (i == 0 || x != last) length = 1;
      else length++;
      last = x;
      if (length > best) best = length;
      ++i;
    }
    cout << best << '\n';
  }
}
