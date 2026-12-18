//! Seats played from outside the engine: each of their decisions goes out as one line of JSON (the seat's riichienv
//! observation, which carries its masked mjai events since its last decision, and its legal actions in mjai form), and
//! comes back as one mjai action, matched to a legal action as riichienv's `Observation.select_action_from_mjai` does.

use std::io::Write;

use serde_json::Value;
use yamawake::riichienv_core::action::{Action, ActionType};
use yamawake::riichienv_core::observation::Observation;
use yamawake::riichienv_core::parser::tid_to_mjai;

/// Append a decision's line: `{"game", "slot", "seat", "obs": the observation, "actions": [mjai actions]}` and a newline.
///
/// # Errors
/// The observation does not serialize.
pub fn request(
    out: &mut Vec<u8>,
    game: i32,
    slot: i32,
    obs: &Observation,
    legal: &[Action],
) -> Result<(), String> {
    write!(
        out,
        "{{\"game\":{game},\"slot\":{slot},\"seat\":{},\"obs\":",
        obs.player_id
    )
    .map_err(|e| e.to_string())?;
    serde_json::to_writer(&mut *out, obs).map_err(|e| format!("observation: {e}"))?;
    out.extend_from_slice(b",\"actions\":[");
    for (i, a) in legal.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        out.extend_from_slice(a.to_mjai().as_bytes());
    }
    out.extend_from_slice(b"]}\n");
    Ok(())
}

/// The legal action that an mjai reply names (riichienv's `select_action`): `hora` the win, `none` the pass, a
/// `dahai` by its tile and (with the tile drawn) `tsumogiri`, a call by its consumed tiles and tile.
///
/// # Errors
/// The reply is not an mjai action, or no legal action matches it.
pub fn select(legal: &[Action], reply: &[u8], drawn: Option<u8>) -> Result<Action, String> {
    let shown = || String::from_utf8_lossy(reply).into_owned();
    let v: Value = serde_json::from_slice(reply).map_err(|e| format!("reply {}: {e}", shown()))?;
    let typ = v["type"].as_str().ok_or_else(|| format!("reply without a type: {}", shown()))?;
    let pai = v["pai"].as_str().unwrap_or("");
    let consumed: Option<Vec<String>> = v.get("consumed").and_then(Value::as_array).map(|a| {
        a.iter()
            .filter_map(|x| x.as_str().map(str::to_string))
            .collect()
    });
    let tile_is = |a: &Action| a.tile.is_some_and(|t| tid_to_mjai(t) == pai);
    let found = match typ {
        "hora" => legal
            .iter()
            .find(|a| matches!(a.action_type, ActionType::Tsumo | ActionType::Ron)),
        "none" => legal.iter().find(|a| a.action_type == ActionType::Pass),
        "dahai" => {
            let picks: Vec<&Action> = legal
                .iter()
                .filter(|a| a.action_type == ActionType::Discard && (pai.is_empty() || tile_is(a)))
                .collect();
            let preferred = match (v.get("tsumogiri").and_then(Value::as_bool), drawn) {
                (Some(tg), Some(d)) => picks.iter().find(|a| (a.tile == Some(d)) == tg),
                _ => None,
            };
            preferred.or(picks.first()).copied()
        }
        _ => {
            let tt = match typ {
                "chi" => ActionType::Chi,
                "pon" => ActionType::Pon,
                "kakan" => ActionType::Kakan,
                "daiminkan" => ActionType::Daiminkan,
                "ankan" => ActionType::Ankan,
                "reach" => ActionType::Riichi,
                "ryukyoku" => ActionType::KyushuKyuhai,
                _ => return Err(format!("unknown mjai action {}", shown())),
            };
            legal.iter().find(|a| {
                if a.action_type != tt {
                    return false;
                }
                match &consumed {
                    Some(c) => {
                        let mut want = c.clone();
                        let mut have: Vec<String> =
                            a.consume_tiles.iter().map(|&t| tid_to_mjai(t)).collect();
                        want.sort();
                        have.sort();
                        let called = matches!(
                            tt,
                            ActionType::Chi | ActionType::Pon | ActionType::Daiminkan | ActionType::Kakan
                        );
                        want == have && (pai.is_empty() || !called || tile_is(a))
                    }
                    None => pai.is_empty() || tile_is(a),
                }
            })
        }
    };
    found
        .cloned()
        .ok_or_else(|| format!("reply {} matches no legal action of {legal:?}", shown()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn act(t: ActionType, tile: Option<u8>, used: &[u8]) -> Action {
        Action::new(t, tile, used.to_vec(), Some(1))
    }

    #[test]
    fn replies_name_legal_actions() {
        let legal = [
            act(ActionType::Discard, Some(17), &[]),
            act(ActionType::Discard, Some(18), &[]),
            act(ActionType::Discard, Some(16), &[]),
            act(ActionType::Pon, Some(17), &[16, 18]),
            act(ActionType::Pon, Some(17), &[18, 19]),
            act(ActionType::Riichi, None, &[]),
            act(ActionType::Pass, None, &[]),
        ];
        let pick = |s: &str, drawn| select(&legal, s.as_bytes(), drawn).unwrap();
        let d = r#"{"type":"dahai","pai":"5m","tsumogiri":true,"actor":1}"#;
        assert_eq!(pick(d, Some(18)).tile, Some(18));
        assert_eq!(pick(&d.replace("true", "false"), Some(18)).tile, Some(17));
        assert_eq!(pick(r#"{"type":"dahai","pai":"5mr"}"#, None).tile, Some(16));
        let p = pick(r#"{"type":"pon","pai":"5m","consumed":["5m","5mr"],"target":0}"#, None);
        assert_eq!(p.consume_tiles, vec![16, 18]);
        assert_eq!(pick(r#"{"type":"reach","actor":1}"#, None).action_type, ActionType::Riichi);
        assert_eq!(pick(r#"{"type":"none"}"#, None).action_type, ActionType::Pass);
        assert!(select(&legal, br#"{"type":"hora"}"#, None).is_err());
        assert!(select(&legal, b"{", None).is_err());
    }

    #[test]
    fn a_request_is_one_line_of_json() {
        let legal = [act(ActionType::Discard, Some(17), &[]), act(ActionType::Pass, None, &[])];
        let obs = Observation::new(
            1,
            Default::default(),
            Default::default(),
            Default::default(),
            vec![3],
            [25000; 4],
            [false; 4],
            legal.to_vec(),
            vec![r#"{"type":"start_game"}"#.into()],
            0,
            0,
            0,
            0,
            0,
            Vec::new(),
            false,
            [None; 4],
            [None; 4],
            None,
            Some(17),
        );
        let mut out = Vec::new();
        request(&mut out, 7, 3, &obs, &legal).unwrap();
        assert_eq!(out.iter().filter(|&&b| b == b'\n').count(), 1);
        let v: Value = serde_json::from_slice(&out).unwrap();
        assert_eq!((v["game"].as_i64(), v["slot"].as_i64(), v["seat"].as_i64()), (Some(7), Some(3), Some(1)));
        assert_eq!(v["obs"]["events"][0].as_str(), Some(r#"{"type":"start_game"}"#));
        assert_eq!(v["actions"][0]["pai"].as_str(), Some("5m"));
        assert_eq!(v["actions"][1]["type"].as_str(), Some("none"));
    }
}
