#include <bits/stdc++.h>
using namespace std;
int main() {
  int n;
  cin >> n;
  static long long left[100005], right[100005];
  for (int i = 0; i < n; ++i) cin >> left[i];
  int j = 0;
  while (j < n) cin >> right[j++];
  long long result = 0;
  for (int i = n - 1; i >= 0; --i) result += left[i] * right[i];
  cout << result << '\n';
}
