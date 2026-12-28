// SPDX-License-Identifier: GPL-3.0-or-later

//! Truth tables for the decisions a result depends on (tests only).
//!
//! A decision made of several conditions is tested with a table in which **every condition changes the outcome
//! by itself**: there are two rows that differ in that condition alone and end differently. A table
//! that lacks such a pair for one of them is refused, so a condition that no test can see is found here and
//! not in a wrong result.

/// Check `decide` against `rows` of (conditions, outcome), and that the rows show what each condition does.
#[track_caller]
pub(crate) fn check<const N: usize>(
    names: [&str; N],
    rows: &[([bool; N], bool)],
    decide: impl Fn([bool; N]) -> bool,
) {
    for (conditions, outcome) in rows {
        assert_eq!(decide(*conditions), *outcome, "{names:?} = {conditions:?}");
    }
    for (k, name) in names.iter().enumerate() {
        let shown = rows.iter().any(|(a, x)| {
            rows.iter()
                .any(|(b, y)| x != y && a[k] != b[k] && (0..N).all(|j| j == k || a[j] == b[j]))
        });
        assert!(
            shown,
            "no two rows differ in `{name}` alone and in their outcome"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::check;

    #[test]
    #[should_panic(expected = "differ in `b` alone")]
    fn a_table_that_does_not_show_a_condition_is_refused() {
        let rows = [([true, true], true), ([false, true], false)];
        check(["a", "b"], &rows, |[a, _]| a);
    }
}
