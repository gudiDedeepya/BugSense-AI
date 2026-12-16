#include <bits/stdc++.h>
using namespace std;
int main() {
  int t;
  cin >> t;
  long long count = 0;
  while (t--) {
    count = 0;
    int n;
    cin >> n;
    for (int i = 0; i < n; ++i) {
      int x;
      cin >> x;
      if (x > 0) ++count;
    }
    cout << count << '\n';
  }
}
