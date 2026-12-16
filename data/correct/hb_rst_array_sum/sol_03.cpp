#include <bits/stdc++.h>
using namespace std;
int main() {
  int t;
  cin >> t;
  long long running = -999;
  for (int test = 0; test < t; ++test) {
    running = 0;
    int n;
    cin >> n;
    vector<long long> numbers(n);
    for (long long &number : numbers) cin >> number;
    for (size_t i = 0; i < numbers.size(); ++i) running += numbers[i];
    cout << running << '\n';
  }
}
