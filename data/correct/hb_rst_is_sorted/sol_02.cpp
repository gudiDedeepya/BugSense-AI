#include <bits/stdc++.h>
using namespace std;
bool nondecreasing;
int main() {
  int t;
  cin >> t;
  while (t > 0) {
    --t;
    nondecreasing = true;
    int n;
    cin >> n;
    vector<int> values(n);
    for (int &x : values) cin >> x;
    for (int i = 1; i < n; ++i)
      if (values[i - 1] > values[i]) nondecreasing = false;
    cout << (nondecreasing ? "YES\n" : "NO\n");
  }
}
