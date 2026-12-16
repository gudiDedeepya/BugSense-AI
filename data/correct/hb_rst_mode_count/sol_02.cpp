#include <bits/stdc++.h>
using namespace std;
static int counts[1001];
int main() {
  int t;
  cin >> t;
  while (t > 0) {
    --t;
    memset(counts, 0, sizeof(counts));
    int n, most = 0;
    cin >> n;
    while (n--) {
      int value;
      cin >> value;
      ++counts[value];
    }
    for (int value = 1; value <= 1000; ++value)
      most = max(most, counts[value]);
    cout << most << '\n';
  }
}
