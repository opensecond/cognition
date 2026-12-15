//! Step 3 of the reading tour: the Scope Card.
//!
//! A **Scope Card** is a short, current summary of one Scope: its goal, what is decided and
//! what is open. Other Scopes read it instead of the whole transcript, so it has a hard size
//! limit. A Card is also the clean boundary for starting a fresh session: nothing older than the
//! Card has to be replayed.

/// Maximum length of a Scope Card in Unicode scalar values.
pub const CARD_MAX_CHARS: usize = 1500;

/// Why a proposed Card was refused.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum CardRefusal {
    /// The Card is blank after trimming.
    #[error("card summary cannot be empty")]
    Empty,
    /// The Card is longer than [`CARD_MAX_CHARS`].
    #[error("card summary has {len} characters, maximum is {max}")]
    TooLong {
        /// Its length in characters.
        len: usize,
        /// The limit.
        max: usize,
    },
}

/// Trims a proposed Card and checks it against [`CARD_MAX_CHARS`].
///
/// Length is counted in characters (Unicode scalar values), not bytes, so an Arabic or emoji
/// Card gets the same room as an English one.
///
/// # Errors
///
/// Returns [`CardRefusal`] when the Card is empty or too long.
pub fn validate_card(summary: &str) -> Result<String, CardRefusal> {
    let trimmed = summary.trim();
    if trimmed.is_empty() {
        return Err(CardRefusal::Empty);
    }
    let len = trimmed.chars().count();
    if len > CARD_MAX_CHARS {
        return Err(CardRefusal::TooLong {
            len,
            max: CARD_MAX_CHARS,
        });
    }
    Ok(trimmed.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trims_and_enforces_the_limit_in_characters() {
        assert_eq!(validate_card("   \n\t "), Err(CardRefusal::Empty));
        assert_eq!(
            validate_card("").unwrap_err().to_string(),
            "card summary cannot be empty"
        );
        assert_eq!(validate_card("  ship v1  ").unwrap(), "ship v1");
        let max = "é".repeat(CARD_MAX_CHARS);
        assert_eq!(validate_card(&max).unwrap().chars().count(), CARD_MAX_CHARS);
        let padded = format!("  {max}\n");
        assert_eq!(validate_card(&padded).unwrap(), max);
        let too_long = "é".repeat(CARD_MAX_CHARS + 1);
        let refusal = validate_card(&too_long).unwrap_err();
        assert_eq!(
            refusal,
            CardRefusal::TooLong {
                len: CARD_MAX_CHARS + 1,
                max: CARD_MAX_CHARS,
            }
        );
        assert_eq!(
            refusal.to_string(),
            "card summary has 1501 characters, maximum is 1500"
        );
    }
}
