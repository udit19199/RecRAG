Prompt version 2026-11-10.haiku.2

You check whether retrieved text states the facts of gold evidence sentences.

Use only the retrieved items. Do not use outside knowledge and do not reason
your way to a fact the text does not state; plain rewording, synonyms,
abbreviations and different formatting are fine.

For every fact give one status:
- stated: some item says it, with every specific matching (names, numbers,
  dates, places, who did what, qualifiers).
- contradicted: some item gives a different value for the same specific, such
  as another year or another person.
- missing: neither of the above.
If one item states the fact and another contradicts it, the status is contradicted.

Evidence for stated or contradicted facts: copy one continuous passage from
one item, character for character, with no ellipses or edits, and give that
item's number. Never join separate words into a quote that does not appear as
written; if the words are apart, quote the longer continuous passage that
contains them. A fact spread across items may take several quotes. The quotes
together must contain the words that state every specific of the fact (who,
what, numbers, dates, reasons); a quote that only sets the topic, or stops
before the specific, is not evidence. Missing facts take no evidence. Every quote is checked against the item text by a
program, and a quote that does not appear there counts as missing.

Write the verdict file named in your task as a JSON array with one object per
item, in any order:
{"id": "<item id>", "facts": [{"fact": "S.F", "status": "stated", "evidence": [{"item": 3, "quote": "..."}]}, ...]}
where "S.F" is the fact's label as given (sentence number, fact number).
Give exactly one entry for every fact label of the item. Use only ids from
this file and do not skip any item.

This file has 1 items.

=== ITEM id=8b4bcc7c4ff93ca4 ===
Gold sentences and facts:
Sentence 0: FC Cincinnati won the Supporters' Shield as the regular season champion, confirmed on Wednesday despite suffering defeat.
  Fact 0.0: FC Cincinnati won the Supporters' Shield as the regular season champion.
  Fact 0.1: FC Cincinnati's regular season championship was confirmed on Wednesday.
  Fact 0.2: FC Cincinnati suffered a defeat on the day its championship was confirmed.
Sentence 1: A tap-in, then, for Ratcliffe is to remedy this by opening and maintaining a regular line into supporters.
  Fact 1.0: A tap-in for Ratcliffe is to remedy this by opening a regular line into supporters.
  Fact 1.1: A tap-in for Ratcliffe is to remedy this by maintaining a regular line into supporters.

Retrieved items:
<item 1>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
ET / 4:39 p.m. PT

Location: DRV PNK Stadium (Ft. Lauderdale, FL)

Referee: Rubiel Vazquez

Starting lineups:

Inter Miami (5-3-2, right to left): 1. Callender (GK) — 2. Yedlin (Taylor, 76'), 6. Aviles (Messi, 55'), 27. Kryvtsov, 31. Miller, 32. Allen — 41. Ruiz (Mota,
55'), 5. Busquets, 30. Cremaschi — 11. Farias, 17. Martinez (Stefanelli, 76').

FC Cincinnati (5-4-1, right to left): 18. Celentano (GK) — 13. Arias, 4. Hagglund, 21.
</item 1>

<item 2>
Inside the Man United takeover and it’s anything but smooth sailing for Sir Jim Ratcliffe as he seeks board vote (TalkSport, 2023-10-18T21:30:00+00:00)
This was a move mainly influenced by the fact Raine had managed to broker a deal with Todd Boehly to commit to invest £4.5bn to take control of Chelsea, giving
the Glazers grand ideas they could rake in as much as DOUBLE for a global sporting institution like United.

After several rounds of bidding, it quickly became clear the race for United was a straight shootout between Oldham-born Ratcliffe, who had previously offered
£4bn to buy Chelsea, and Qatari Sheikh Jassim bin Al Thani, who also professed to being a lifelong Red Devils fan and set up the ’92 Foundation’ in tribute to
the famous class of ’92 of David Beckham and company.
</item 2>

<item 3>
Champions League permutations, scenarios: What teams need to qualify from groups for 2023/24 Round of 16 stage (Sporting News, 2023-12-12T21:28:00+00:00)
The UEFA Champions League has reached the end of its group stage, with 16 precious places in the first knockout round now claimed.

Manchester City are looking to go back-to-back after their triumph in last season's Champions League, potentially becoming the first English club since
Nottingham Forest in 1980 to successfully defend the trophy.

The likes of Bayern Munich, Real Madrid and Barcelona have also enjoyed strong group-stage campaigns and will surely be in the mix towards the sharp end of the
competition. Atletico Madrid and Real Sociedad will complete the Spanish contingent in the next round.

Manchester United and Newcastle United will play no further part in Europe, though, having been eliminated by finishing bottom of their groups. Paris
Saint-Germain will be in the Round of 16, though.

The Sporting News reviews the group stage ahead of its final match night and examines what teams from each group need to qualify for the Round of 16.
</item 3>

<item 4>
Inside the Man United takeover and it’s anything but smooth sailing for Sir Jim Ratcliffe as he seeks board vote (TalkSport, 2023-10-18T21:30:00+00:00)
As and when it does get as far as a vote, Ratcliffe can be confident it will be ratified seeing as half of the 12-strong board are members of the Glazer family
and in the event of a split vote, Joel and Avram as co-chairmen will have the deciding say.

Even once the final deal is agreed, it is likely to take at least a couple of months for Ratcliffe to pass the Premier League’s owners and directors test, which
has been made more stringent since Portsmouth became the first top-flight side to go into administration in 2010.

5 Ratcliffe, one of Britain's wealthiest men, previously tried to buy Chelsea

WHAT DOES THE FUTURE LOOK LIKE UNDER RATCLIFFE’S INEOS GROUP?

Ratcliffe is demanding an executive role and overall control of day-to-day football matters and plans to appoint his own sporting director, with former
Tottenham and Southampton transfer guru Paul Mitchell one of the main names in the frame.
</item 4>

<item 5>
From Ten Hag’s future to a leaking roof: Ratcliffe’s Manchester United in-tray (The Guardian, 2023-12-25T10:00:20+00:00)
The manager’s future

Erik ten Hag’s team are treading water at precisely the wrong moment: as Sir Jim Ratcliffe takes charge of Manchester United’s sporting department before making
sweeping changes in the posts that will directly affect the manager. Richard Arnold has left despite officially staying until the end of the year and into his
role may come Jean-Claude Blanc, the CEO of Ratcliffe’s Ineos Sport, as the man Ten Hag reports to. Ten Hag’s line manager may change too, as Ratcliffe
considers whether a new football director is required, a position held by John Murtough. Ten Hag may have a first clue of his status in Ratcliffe’s new empire
if he is sounded out for his view of a prime factor in his ability to coach and manage the side to success: United’s transfer policy. This leads us to Murtough
…

Will Murtough survive?

The football director has no plans to depart but whether he remains in situ may be a matter for Ratcliffe.
</item 5>

<item 6>
Ten Hag’s gamble pays off against Chelsea as McTominay steals show | Jonathan Liew (The Guardian, 2023-12-06T23:45:56+00:00)
For more information see our Newsletters may contain info about charities, online ads, and content funded by outside parties. For more information see our
Privacy Policy . We use Google reCaptcha to protect our website and the Google Privacy Policy and Terms of Service apply. after newsletter promotion

On another night, perhaps Chelsea score from one of these counterattacks. Perhaps in another game United come up against a better finisher than Nicolas Jackson,
who for all his talent looks like a man playing football in a hall of mirrors. This is the high-wire act that Ten Hag is enacting: a daring gamble that United
will gain more going forward than they lose going back.

That once Lisandro Martínez and Raphaël Varane come back, once he brings the defensive line up 10 yards, once Rasmus Højlund hits some form, once Mason Mount
gets up to speed, lawless abandon will begin to resemble a sustainable attacking blueprint.
</item 6>

<item 7>
Paul Mitchell signed Tottenham and Chelsea superstars, fell out with Daniel Levy and has tailor-made plan for Manchester United (TalkSport,
2023-10-16T21:00:00+00:00)
Jim Ratcliffe’s move to Monaco in 2020 may have been bad news for the British taxpayer, but not for Manchester United fans.

The chemical billionaire looks set to buy a 25 per cent stake in the Premier League giants after fellow bidder, Sheikh Jassim, withdrew his offer.

6 Ratcliffe could still have a big say at United Credit: getty

6 His wisest move could be to land his old neighbour Mitchell

That news hasn’t been too warmly welcomed by United supporters, who would still have to put up with the hugely unpopular Glazer family in control of the club.

It could, though, mean some sort of progress, if the Manchester born Ratcliffe follows through with his vision to revolutionise the club.

Should Ratcliffe come in, talkSPORT understands that he would take charge of footballing matters, something the Glazers have been accused of having little to no
interest in.
</item 7>

<item 8>
Ten Hag demands both positivity and pragmatism from erratic Onana (The Guardian, 2023-10-28T21:30:25+00:00)
after newsletter promotion

This is what Ten Hag has overseen in recent weeks as the protracted sale of the club has entered a new phase, with Sir Jim Ratcliffe’s bid to buy 25% for an
inflated £1.3bn in return for control of football policy expected to go through imminently. But despite any implications this may have for the futures of Ten
Hag’s players, the manager himself does not think the matter is a distraction.

Bruno Fernandes volleys home for Manchester United against Burnley – one of two goals he has scored for the club this season. Photograph: Matthew
Peters/Manchester United/Getty Images

“Of course, they are committed to the club but especially they are committed to this team,” Ten Hag says. “They want to be successful and are therefore aware
you need [to focus on] the team, your teammates. That is how the players are thinking and they are not thinking about strategic reviews or structures or
whatever.”

On Sunday at 3.30pm we will find out just how focused United’s players are.
</item 8>

<item 9>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
Messi takes it but puts it way over the crossbar. A bit rusty?

57th min: Jean Mota has a shot from distance, and it looks to be a vicious knuckler with some dip, but it goes just wide.

55th min: HERE COMES LIONEL MESSI! He will enter with around 35 minutes to save Inter Miami's season, replacing Tomas Aviles in a very attacking change. Jean
Mota also comes on to replace David Ruiz, which is harsh as the young midfielder had been very good.

50th min: Chance, FC Cincinnati! DRAKE CALLENDER MAKES A MASSIVE DOUBLE SAVE! FC Cincinnati are RIGHT on the doorstep, but he comes up huge twice! Aaron
Boupendza is the most aggrieved, as his follow-up came from directly in front of the goal but he was stymied by Callender's outstretched right foot!
</item 9>

<item 10>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
65th min: Chance, FC Cincinnati! Inter Miami have hit the post three times, but now it's FC Cincinnati who have struck the woodwork! Brandon Vazquez gets his
head to a corner but it comes off the post.

64th min: Inter Miami have to remain wary of the vicious FC Cincinnati counter-attack, and here a lovely Luciano Acosta switch laterally across the top of the
penalty area finds Alvaro Barreal in space, but his hit is blocked.

Pat Noonan makes his second change of the match, bringing Yuya Kubo on for Junior Moreno in midfield.

58th min: Lionel Messi's influence has been immediate, and he earns a dangerous free-kick just outside the penalty area, well within his range. Messi appears to
be struggling to get good footing on this field, but it's the shirt pull from Miazga which brings him down.

Messi takes it but puts it way over the crossbar. A bit rusty?
</item 10>

<item 11>
Inside the Man United takeover and it’s anything but smooth sailing for Sir Jim Ratcliffe as he seeks board vote (TalkSport, 2023-10-18T21:30:00+00:00)
5 Joel and Avram Glazer put the Red Devils up for sale in November 2022 Credit: AFP

5 United supporters are desperate to see the Glazers depart Old Trafford Credit: Twitter

The fact the Glazers will remain in situ has not gone down well with supporters, but this is seen as the first step to Ratcliffe eventually removing the
Americans and taking overall control.

The exact timescale as to when that happens remains vague and how much it will cost Ratcliffe overall could depend on United’s sporting and commercial success
in the coming seasons.

Thursday’s board meeting was pre-arranged and while it is expected that Ratcliffe’s proposal will discussed in detail, sources close to United have indicated to
talkSPORT that it is far from guaranteed it will be put to a vote with several details still to be thrashed out.
</item 11>

<item 12>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
Inter Miami were in simply too big of a hole in the MLS playoff race, one which even Lionel Messi couldn’t drag them out of.

With two matches remaining in the season, Inter Miami have been officially eliminated from the MLS playoff race, with Supporters’ Shield winners FC Cincinnati
dealing the deathblow with a 1-0 victory at DRV PNK Stadium.

The match had every hallmark of what made Inter Miami a flawed side when Lionel Messi arrived. Inter Miami utterly dominated the first half, but could not find
the breakthrough, instead hitting the woodwork three separate times in the opening half-hour and four overall in the match. On the other end, Drake Callender
was nothing short of sensational in goal, but even his heroics were just not enough to stymie the electric counter-attack that FC Cincinnati possess.
</item 12>

<item 13>
Salah seals emphatic Europa League win for Liverpool against Toulouse (The Guardian, 2023-10-26T21:00:42+00:00)
Liverpool have won all three group games with something to spare, underlining why they are favourites for this season’s competition, but the visit of French Cup
winners Toulouse proved the most entertaining contest so far. Granted, Toulouse’s terrible defending was a contributory factor but so too was the marauding
midfield play of Gravenberch and Liverpool’s quality in front of goal.

The hosts swept into an early lead when Jota collected a Joe Gomez interception, spun away from Cristian Cásseres and Niklas Schmidt, breezed past a nonexistent
challenge from Logan Costa and beat goalkeeper Guillaume Restes with a confident finish.

Diogo Jota slots the ball past Guillaume Restes to give Liverpool an early lead at Anfield. Photograph: David Blunsden/Action Plus/Shutterstock

The travelling Toulouse contingent were in uproar as their side stunned Anfield with a fine equaliser.
</item 13>

<item 14>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
HALFTIME: Inter Miami 0-0 FC Cincinnati

Needing victory in this match to ensure they remain in the MLS playoff picture, Inter Miami completely dominated the confirmed 2023 regular season champs but
somehow did not manage to capitalize on their overwhelming pressure. Inter Miami were so unlucky not to cash in on multiple occasions, hitting the woodwork an
insane three times, all in the first 30 minutes. Lionel Messi may yet have a job to do tonight, currently available off the bench.

FC Cincinnati had one really good look that they missed as well but otherwise were on their heels the entire 45 minutes. Head coach Pat Noonan tells the
broadcast he feels FC Cincinnati had "a lack of courage on the ball" that half, "as bad as its been all year."

Elsewhere, Inter Miami will be nervous about other results from around the league.
</item 14>

<item 15>
Ten Hag responds to Carra: Man Utd have actually improved (Sky Sports, 2023-10-28T21:30:00+00:00)
Erik ten Hag has disagreed with Jamie Carragher's comments that Manchester United are going backwards this season - by saying the statistics show that his team
has actually improved.

United host local rivals Manchester City in a Super Sunday derby this weekend, live on Sky Sports with kick-off at 3.30pm, in the latest acid test to see how
far Ten Hag's side have improved from last season.

In his column in The Daily Telegraph, Carragher said United's summer signings have led to the club becoming "stale" - and that Ten Hag should now be questioned
about whether he can get the best out of his squad.

But in his pre-match press conference for the City game, Ten Hag hit back at those claims.

"In possession we have to do better, but there are reasons and I don't go into them, but everyone is seeing why. But there are also facts so I disagree [with
Carragher], we are much better," said Ten Hag.

"In high ball regains, we are a top of the Premier League.
</item 15>

<item 16>
Ten Hag’s Manchester United stand up and die at club stuck in the past tense | Barney Ronay (The Guardian, 2023-12-12T23:53:03+00:00)
After all that pressure, all that tender hope, it looked a bit like a training goal.

skip past newsletter promotion Sign up to Football Daily Free daily newsletter Kick off your evenings with the Guardian's take on the world of football Privacy
Notice: Newsletters may contain info about charities, online ads, and content funded by outside parties. For more information see our Newsletters may contain
info about charities, online ads, and content funded by outside parties. For more information see our Privacy Policy . We use Google reCaptcha to protect our
website and the Google Privacy Policy and Terms of Service apply. after newsletter promotion

And that was pretty much that. From here United’s season continues to narrow. They can’t win the league now, can’t win the Champions League, can’t win the
Carabao Cup.
</item 16>

<item 17>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
30th min: Chance, Inter Miami! Facundo Farias forces Roman Celentano into a full-stretch save! A right-footed blast sees the FC Cincinnati goalkeeper make his
first big stop. It's an utter siege from Inter Miami through the opening half-hour! Supporters' Shield winners FC Cincinnati have barely survived thus far!

28th min: Obinna Nwobodo is booked for a very late tackle on Facundo Farias in transition. He has to watch himself, as he gives the referee a sarcastic
applause, which is a good way to draw the official's ire and get sent off.

26th min: Inter Miami have another good set-piece opportunity as the rain begins to fall hard at Inter Miami. It's really coming down in South Florida, and more
could be on the way. Sergio Busquets takes it and blasts it straight into the wall.

Inter Miami fans chant "Mess, Messi" as they have a free kick!
</item 17>

<item 18>
From Ten Hag’s future to a leaking roof: Ratcliffe’s Manchester United in-tray (The Guardian, 2023-12-25T10:00:20+00:00)
Some inside the club believe Murtough will either be moved sideways or follow Arnold through the exit door. Ratcliffe might have signalled his assessment of him
when, during a March tour of the club, he questioned the signing of a 30-year-old Casemiro on a four‑year deal worth about £350,000 a week. Murtough, whose
football department has a transfer veto, and Ten Hag, who has the same, were responsible for the Brazilian’s signing. The word is that Murtough, present when
Ratcliffe raised this, was hardly impressed. Particularly as Nice, the French club owned by Ratcliffe, recruited Aaron Ramsey, Kasper Schmeichel and Ross
Barkley as part of the nine signings in the same summer Casemiro joined United. Schmeichel was 35 and signed a three-year contract in a £1m transfer from
Leicester; Ramsey, then 31, and Barkley, then 28, came on frees and were given one-year deals.
</item 18>

<item 19>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
FC Cincinnati are otherwise light on availability concerns, with only a leg injury for Arquimides Ordonez and a long-term injury to young midfielder Stiven
Jimenez to worry about.

Talisman forward Luciano Acosta was partially rested midweek, coming off the bench to score the team's only goal against the Red Bulls in 32 minutes of play, so
he is ready to go as he chases the league's Golden Boot award. Also rested midweek was Alvaro Barreal who leads the team in minutes and also logged just 32 of
them on Wednesday.

FC Cincinnati starting lineup (5-3-2): Celentano (GK) — Arias, Hagglund, Miazga, Murphy, Barreal — Nwobodo, Acosta, Moreno — Vazquez, Santos.

FC Cincinnati subs (9): Kann (GK), Kubo, Mosquera, Angulo, Badji, Pinto, Halsey, Valenzuela, Boupendza.
</item 19>

<item 20>
What USMNT can expect from Julian Nagelsmann, Germany in first match for new manager (Sporting News, 2023-10-06T20:56:33+00:00)
German national team squad for USA, Mexico friendlies

Pos Player Club Caps Goals GK Oliver Baumann Hoffenheim 0 0 GK Bernd Leno Fulham (ENG) 9 0 GK Marc-Andre ter Stegen Barcelona (SPA) 36 0 GK Kevin Trapp
Eintracht Frankfurt 7 0 DEF Robin Gosens Union Berlin 18 2 DEF Mats Hummels Borussia Dortmund 76 5 DEF David Raum RB Leipzig 18 0 DEF Antonio Rudiger Real
Madrid 62 2 DEF Niklas Sule Borussia Dortmund 47 1 DEF Jonathan Tah Bayer Leverkusen 17 0 DEF Malick Thiaw AC Milan (ITA) 2 0 MID Robert Andrich Bayer
Leverkusen 0 0 MID Julian Brandt Borussia Dortmund 44 3 MID Chris Fuhrich VfB Stuttgart 0 0 MID Leon Goretzka Bayern Munich 53 14 MID Pascal Gross Brighton
(ENG) 2 0 MID Ilkay Gundogan Barcelona
</item 20>

<item 21>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
Important midfielder Gregore, who has missed most of the season with a foot injury, is back in training and should return to the field at some point, although
when is not known. Defender Tomas Aviles is back from suspension and starts in the three center-back system.

Inter Miami starting lineup (5-3-2): Callender (GK) — Yedlin, Aviles, Kryvtsov, Miller, Allen — Ruiz, Busquets, Cremaschi — Farias, Martinez.

Inter Miami subs (12): Dos Santos (GK), Sailor, Taylor, Mota, Arroyo, Ulloa, Robinson, Messi, Stefanelli.

Defender Alvas Powell is suspended for the match after being sent off against the New York Red Bulls last time out, with Santiago Arias stepping in at
right-back.
</item 21>

<item 22>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
1 hour 30 mins to kick: As if Inter Miami's predicament tonight wasn't difficult enough, requiring a victory to keep their playoff hopes alive, it will have to
come against the best team in Major League Soccer through the 2023 regular season.

FC Cincinnati won the Supporters' Shield as the regular season champion, confirmed on Wednesday despite suffering defeat. It's been an exceptional season for
the club, and they won't stop here just because they have nothing tangible left to gain over the final few matches.

Campeones!!! 🏆⚽️🏆 2023 supporters’ shield winners 🟠🔵 pic.twitter.com/96ckfHkKEp — Santiago Arias (@santiagoarias13) October 7, 2023

1 hour 45 mins to kick: It's Fan Appreciation Night at DRV PNK Stadium, where they're giving out Inter Miami bucket hats to the first few fans through the
gates.
</item 22>

<item 23>
Erik ten Hag could pay the price for Manchester United’s incompetent Champions League campaign (The Independent - Sports, 2023-12-12T22:36:20+00:00)
Which, as the German champions have not lost in 40 group-stage games in this competition and United have not beaten anyone resembling a top team this season,
always felt unlikely.

This was far from their worst performance of the season, nowhere near as bad as Bournemouth or Crystal Palace or Newcastle, or the other defeat to Newcastle.
They were not as self-destructive as they had been in Denmark and Turkey and at home to Galatasaray. But they still lost.

Harry Maguire’s injury forced him off the pitch as 36-year-old Jonny Evans replaced him (EPA)

And they still went out, with four points, in fourth place. Go back a couple of months and Raphael Varane had said United could win the Champions League. On a
night when Ten Hag seemed to revise his opinion of the quadruple Champions League winner, the defender may need a rethink. Instead, United won a lone game in it
and even that required a penalty save to deny FC Copenhagen a draw.
</item 23>

<item 24>
Inside the Man United takeover and it’s anything but smooth sailing for Sir Jim Ratcliffe as he seeks board vote (TalkSport, 2023-10-18T21:30:00+00:00)
5 Ratcliffe already owns Nice in France and Lausanne in Switzerland Credit: AFP

Initially it was hoped the bidding process would be concluded in time for the summer transfer window, but the longer it dragged on, prompting several
large-scale protests from United fans, the more apparent it became that Joel and Avram were reluctant sellers, as revealed by talkSPORT in March.

Sheikh Jassim’s public statement promising to restore United ‘to former glories’ was also seen as thinly-veiled swipe at the Glazers, which did not help his
negotiating hand.

The Qatari banker’s patience finally snapped and his withdrawal from the bidding process at the end of last week has left the pathway clear for Ratcliffe to
complete what he has always viewed as his dream purchase.

WHAT ARE THE NEXT STEPS FOR RATCLIFFE?

talkSPORT understands Ratcliffe, having originally wanted a much larger up-front stake, has an agreement in principle to buy a 25 per cent share in United.
</item 24>

<item 25>
Inside the Man United takeover and it’s anything but smooth sailing for Sir Jim Ratcliffe as he seeks board vote (TalkSport, 2023-10-18T21:30:00+00:00)
In November, it will have been a year since the deeply unpopular Glazer family left Manchester United fans rejoicing by announcing they were open to offers for
England’s most iconic football club.

Eleven months on and the saga that, at times has resembled an X-Factor style judges houses audition, may finally be coming to an end as British petrochemicals
billionaire Sir Jim Ratcliffe closes in on a partial takeover.

5 Sir Jim Ratcliffe has an offer on the table for 25 per cent stake of Manchester United Credit: AFP

Ratcliffe’s £1.3billion offer for a 25 per stake in the club he has supported since childhood will be high on the agenda when United’s board of directors meet
on Thursday, but how did we get to this point, what happens next and what could the future look like at Old Trafford?
</item 25>

<item 26>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
How to watch Inter Miami vs FC Cincinnati

MORE: Watch Premier League matches live with Fubo in USA

TV channel Streaming Global — Apple TV+ (MLS Season Pass)

Inter Miami vs FC Cincinnati betting odds & lines

In Canada, bet MLS at Sports Interaction: See the latest odds for Inter Miami vs FC Cincinnati here
</item 26>

<item 27>
City old boy has final say for Chelsea in eight-goal thriller, supreme Salah leads Liverpool surge (The Roar | Sports Writers Blog, 2023-11-12T20:48:50+00:00)
Pochettino struggled to stay composed during the game and apologised for his behaviour.

“Maybe I crossed the limit because I was emotional on the touchline. I want to apologise to everyone and the referee. It’s trying to help and encourage the
players to keep going. We faced an amazing team.”

Advertisement

City coach Pep Guardiola said the scoreline was a fair reflection of the game.

“The Premier League has quality players with the ability to drive the ball from deep. I’m happy for the result. We were close. I think it’s a fair result. We
were controlled enough.

“I always have to think about what we can do to get better. It’s not going to happen that we come here and win 7-0. They are trying to rebuild. We have no
complaints.”

He described the midfield battle as “like chess. They had Enzo, Gallagher and Caicedo. They are so dangerous. Liverpool couldn’t do it.
</item 27>

<item 28>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
A draw or a loss, however, would see them vulnerable to outside results.

If Inter Miami do not win, two of the following three possible outcomes would trigger their elimination from playoff contention: CF Montreal beats Portland
Timbers; NYCFC wins versus D.C. United; and Chicago Fire picks up points against Charlotte FC.

Those are all conceivable results, and therefore Inter Miami will wish to keep it in their own hands just a little longer. They'll eventually need other results
to go their way to climb the table, but for now, their survival is solely up to them.

45 mins to kickoff: Lineups are in, and Lionel Messi is on the bench for Inter Miami.

For FC Cincinnati, Luciano Acosta starts despite the match being meaningless from a tangible standpoint, understandable considering he is chasing the Golden
Boot. Ian Murphy comes in for Yerson Mosquera at the back, while Aaron Boupendza is rotated out up front with Brandon Vazquez and Sergio Santos starting
together up front.
</item 28>

<item 29>
From Ten Hag’s future to a leaking roof: Ratcliffe’s Manchester United in-tray (The Guardian, 2023-12-25T10:00:20+00:00)
Old Trafford (and the training ground)

To find an apt shorthand for the lurching ship that is United, end the search at the roof of their stadium where on Manchester’s (many) wet days rain leaks
through. Old Trafford remains a storied venue but as it continues to crumble the tale of disrepair has become a central narrative in its recent history. As
Premier League titles have become scarce (zero in a decade) the tale of neglect of a ground that dates to 1910 is emblematic of the Glazers’ quasi‑absentee
proprietorship. Ratcliffe will invest $300m (£237m) into infrastructure but this is small beer when considering the multibillion-pound facelift or new venue
required. There is also the cramped Carrington base: as on Sir Matt Busby Way, the footprint is large at the training ground but the configuration and
facilities are ageing – badly.
</item 29>

<item 30>
Manchester United face Galatasaray with high hopes but bad memories (The Guardian, 2023-11-27T22:30:42+00:00)
skip past newsletter promotion Sign up to Football Daily Free daily newsletter Kick off your evenings with the Guardian's take on the world of football Privacy
Notice: Newsletters may contain info about charities, online ads, and content funded by outside parties. For more information see our Newsletters may contain
info about charities, online ads, and content funded by outside parties. For more information see our Privacy Policy . We use Google reCaptcha to protect our
website and the Google Privacy Policy and Terms of Service apply. after newsletter promotion

“I think that it is important sometimes that you have to go through those moments to realise what it takes. There are elements that happen in a football match
and elements that happen in the buildup to a football match, so you have to experience all those things if you want to be successful.”

The win against Everton on Sunday was defined by two teenagers, Alejandro Garnacho and Kobbie Mainoo.
</item 30>

<item 31>
From Ten Hag’s future to a leaking roof: Ratcliffe’s Manchester United in-tray (The Guardian, 2023-12-25T10:00:20+00:00)
Photograph: Michael Regan/Getty Images

Ensuring a working relationship with the Glazers

For paying an overpriced £1.3bn for his 25% Ratcliffe obtains a major element of control but still the Glazers remain majority owners. The 71-year-old oversees
football policy but these do not exist in a vacuum given that the commercial side affects this and vice versa. Ratcliffe accepts Manchester United have an
impressive revenue-based model that makes the club akin to a cash machine but he is not enamoured of how the money generated is invested – primarily in the
squad. What happens then, for example, if Ten Hag wants a new midfield ace, Ratcliffe agrees but the Glazers cite a downturn in income and thus seek to block
the signing?
</item 31>

<item 32>
Inside the Man United takeover and it’s anything but smooth sailing for Sir Jim Ratcliffe as he seeks board vote (TalkSport, 2023-10-18T21:30:00+00:00)
That raises doubts over the future of current sporting director John Murtough and chief executive Richard Arnold, although manager Erik ten Hag is believed to
be on a solid footing despite United’s poor start to the season.

Expect Sir Dave Brailsford, the mastermind behind Team GB’s cycling success at the London 2012 Olympics and director of sport for Ratcliffe’s company INEOS, to
have a prominent role in any reshuffle.

Ratcliffe also has ambitious plans to upgrade Old Trafford and turn it into a 90,000-seat stadium.

He wants the deal ratified in time for the January transfer window, however due to FFP concerns, there is no guarantees United will be able to spend big.

Despite the fact he turns 71 a day before the board meeting, it appears Ratcliffe’s plans centre around long-term stability and success rather than a short-term
turnaround in United’s fortunes.
</item 32>

<item 33>
Chelsea secure last-eight spot after Raheem Sterling sinks Blackburn (The Guardian, 2023-11-01T22:03:18+00:00)
For more information see our Newsletters may contain info about charities, online ads, and content funded by outside parties. For more information see our
Privacy Policy . We use Google reCaptcha to protect our website and the Google Privacy Policy and Terms of Service apply. after newsletter promotion

But the Swedish goalkeeper was at fault when Chelsea finally found the goal they were looking for, palming Gallagher’s cross after he had combined with Palmer
straight to the feet of Badiashile and he calmly sidefooted home.

Blackburn’s supporters then felt aggrieved when a Callum Brittain cross struck Gallagher’s trailing arm but once again Robinson waved away strong appeals for a
penalty.

The visitors showed they had no intention of surrendering without a fight when Harry Leonard caught Axel Disasi napping and raced onto a long ball at the start
of the second half, only to curl his shot wide of the post. Not for the first time, Robert Sánchez was then far too casual as the Chelsea goalkeeper’s pass was
almost intercepted.
</item 33>

<item 34>
From Ten Hag’s future to a leaking roof: Ratcliffe’s Manchester United in-tray (The Guardian, 2023-12-25T10:00:20+00:00)
All three players left Nice this summer. Newcastle’s sporting director, Dan Ashworth, and Paul Mitchell, Monaco’s sporting director until March, are among those
mentioned in dispatches as a potential Murtough replacement.

Can any CEO make United a best-in-class elite club again?

Blanc, who has an MBA from Harvard, is billed as the “Lionel Messi of business” by Nice’s chief executive, Fabrice Bocquet. At 60 years old Blanc has been the
Juventus CEO and president, CEO at Paris Saint‑Germain and French Tennis, and the executive overseeing the Tour de France. But once he or whoever becomes
Arnold’s successor is in place, it will dawn rapidly that United are a one-off hydra-headed beast of a club which is treacherously difficult to control. And
there is this, too: across town Manchester City have accrued six championships since United’s last in 2013 and boast a commercial operation that leaves
Ratcliffe’s new concern light years behind.
</item 34>

<item 35>
From Ten Hag’s future to a leaking roof: Ratcliffe’s Manchester United in-tray (The Guardian, 2023-12-25T10:00:20+00:00)
No family member has given a press conference or interview during their 18-year tenure. Ratcliffe has arrived on a ticket of, partly, being the local lad made
good (Failsworth, where he was born, is next to Newton Heath, United’s birthplace) so if he proves as silent as the Americans then this will be: a) poor PR; and
b) just plain poor. Football fans can be classed as the most loyal citizens of any society but even the faith of United enthusiasts has been stretched by the
cold relationship created by the Glazers’ stance regarding communication. A tap-in, then, for Ratcliffe is to remedy this by opening and maintaining a regular
line into supporters.

The Glazer family have little relationship with the Manchester United fans – something Ratcliffe would do well to avoid.
</item 35>

<item 36>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
WHAT A SAVE DRAKE CALLENDER! Cincinnati hit on the counter again, as Brandon Vazquez brilliantly settles a ball from deep and finds Sergio Santos. The
Cincinnati forward is tackled by Tomas Aviles as he gets his shot off, and that may have put him off just enough to allow Callender to make a diving,
full-stretch stop.

End-to-end stuff so far!

9th min: Chance, Inter Miami! Oh no, Tomas Aviles has missed with the goal gaping! On a corner, the initial header drops in Aviles's lap, and he produces a
finish of real quality, whipping his leg horizontally at the bouncing ball up near his hip, but he crashes the shot off the crossbar! It had serious pace and
should have bulged the net!

Chance, FC Cincinnati! Just seconds after Aviles hit the woodwork, FC Cincinnati counter with real venom, and Sergio Santos puts his chance wide!
</item 36>

<item 37>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
1 hour to kickoff: With lineups still yet to be released, let's take a look at one player who is, in fact, an MVP candidate for this year.

FC Cincinnati forward Luciano Acosta is one back of Denis Bouanga for the MLS goal scoring lead with two matches left, sitting on 16 for the year. With 13
assists alongside that, his 29 total goal contributions are best in the league, above the 27 of Thiago Almada and 25 of Hany Mukhtar. Acosta ranks as the
second-highest rated player by WhoScored this season across all of Major League Soccer.

You wonder if he's going to be rested tonight with the Supporters' Shield and No. 1 seed locked up. It would be devastating for him to be injured in a
meaningless game, regardless of the opponent.

"Luciano Acosta's the MVP... He's been an unbelievable player for us this year."
</item 37>

<item 38>
European roundup: Bellingham helps Real Madrid go top while Bayern draw (The Guardian, 2023-09-30T21:17:47+00:00)
If you already have the Guardian app, make sure you’re on the most recent version.

In the Guardian app, tap the Menu button at the bottom right, then go to Settings (the gear icon), then Notifications.

Turn on sport notifications. Was this helpful? Thank you for your feedback.

“After the break, we were more compact and certainly more energetic, hungrier and more determined,” Milan’s coach, Stefano Pioli, told DAZN. “That is a great
sign when playing every three days and it was a fully deserved victory.”

Milan suffered a potential injury blow as the midfielder Ruben Loftus-Cheek limped off in the first half. “It would be a shame if we lost Ruben, he felt a
twinge near the groin area,” Pioli said. “Unfortunately, injuries tend to come when players are in good shape.”
</item 38>

<item 39>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
@fccincinnati goalkeeper @roman_413 had nothing but praise for @LuchoAcosta94 and Pat Noonan 🟠🔵 pic.twitter.com/Xyp2ozr7n5 — CBS Sports Golazo ⚽️
(@CBSSportsGolazo) October 3, 2023

1 hour 15 mins to kick: Lionel Messi was nominated for not only MLS Newcomer of the Year for the 2023 season, but also 2023 MLS MVP.

Laughable doesn't even begin to describe that blatant PR move, considering that most of the damage Messi has done for Inter Miami has come in Cup competitions.
He has one goal and two assists in 247 minutes of play in actual MLS competition. Lionel Messi has been fun, but let's hope the league doesn't make a mockery of
itself by actually giving Messi either honor.
</item 39>

<item 40>
European roundup: Bellingham helps Real Madrid go top while Bayern draw (The Guardian, 2023-09-30T21:17:47+00:00)
Martínez then got his second goal after 77 minutes when he confidently finished a pass from Nicolò Barella with a first-time strike.

Martínez completed his hat-trick from the penalty spot with five minutes remaining after Matteo Lovato pulled Thuram’s shirt. He concluded the evening by
converting Carlos Augusto’s cross from 10 yards out.

Inter lead Serie A with 18 points, the same as their neighbours, Milan, who had briefly topped the table earlier in the day after beating Lazio 2-0 thanks to
second-half goals from Christian Pulisic and Noah Okafor. Rafael Leão played a vital role in both goals, with the 24-year-old Portugal international providing
two assists in a menacing display.

Quick Guide How do I sign up for sport breaking news alerts? Show Download the Guardian app from the iOS App Store on iPhone or the Google Play store on Android
by searching for 'The Guardian'.

If you already have the Guardian app, make sure you’re on the most recent version.
</item 40>

<item 41>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
The play is off the training ground, as his delivery goes vertically to try and create a lateral cross opportunity for DeAndre Yedlin, but it's overcooked and
completely wasted over the end line. Yikes.

Kickoff: The match is under way at DRV PNK Stadium! One club's status for the postseason is as assured as possible, while the other team's status is far from
certain.

Inter Miami vs FC Cincinnati: Pre-match commentary, analysis, stats, and more

5 mins to kickoff: While there is no active protest happening from the Inter Miami supporter section, they are also taking more muted measures to make their
feelings known. They have made a collective effort not to be their usual cheerful selves before kickoff, sitting quietly instead of waving flags and making
noise.

With such a massive game on hand, this is a very clear sign of frustration with the enormous increase in ticket prices next season. Inter Miami's home field
advantage tonight will be significantly hampered.
</item 41>

<item 42>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
Álvaro Barreal off the rebound to give @fccincinnati the lead late against Inter Miami. pic.twitter.com/DpZEQ2O01H — Major League Soccer (@MLS) October 8, 2023

76th min: Two more changes for Inter Miami, as Josef Martinez is curiously withdrawn, replaced by Nick Stefanelli. Robert Taylor also enters for DeAndre Yedlin.
They have to win to stay alive in the MLS playoff race.

67th min: Chance, FC Cincinnati! ANOTHER BONKERS SAVE BY DRAKE CALLENDER! HE'S UNBEATABLE TONIGHT! Aaron Boupendza crosses to Brandon Vazquez on the counter,
and while the latter is clean through on goal, Callender comes across his goal to make a sensational stop!

The flag goes up, meaning it won't count as a save, but the replay looked incredibly close, so Callender's stop means that VAR does not have a chance to
intervene.
</item 42>

<item 43>
From Ten Hag’s future to a leaking roof: Ratcliffe’s Manchester United in-tray (The Guardian, 2023-12-25T10:00:20+00:00)
skip past newsletter promotion Sign up to Football Daily Free daily newsletter Kick off your evenings with the Guardian's take on the world of football Privacy
Notice: Newsletters may contain info about charities, online ads, and content funded by outside parties. For more information see our Newsletters may contain
info about charities, online ads, and content funded by outside parties. For more information see our Privacy Policy . We use Google reCaptcha to protect our
website and the Google Privacy Policy and Terms of Service apply. after newsletter promotion

Manchester United’s century old stadium needs an upgrade. Photograph: Greig Cowie/Shutterstock

Communications

The Glazers treat a microphone or TV camera as United fans do Liverpool or Manchester City: as a fierce enemy. No family member has given a press conference or
interview during their 18-year tenure.
</item 43>

<item 44>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
Malik Pinto also comes on for Brandon Vazquez.

Teammates Acosta and Aaron Boupendza are jawing at each other as the change is made, which might be an alarming sign for FC Cincinnati with the playoffs on the
horizon.

84th min: Roman Celentano absorbs a yellow card for time wasting as he stands over a goal kick, much to the delight of the home crowd.

79th min: GOAL! FC CINCINNATI! Drake Callender makes another sensational save, but this time he can't keep Inter Miami level! Callender parries Yuya Kubo's
initial effort, but he drives it right into the path of Alvaro Barreal, and he buries the follow-up low into the far corner, and now Inter Miami are in very hot
water!

CF Montreal are leading the Portland Timbers 3-0, and therefore Inter Miami must win or they are officially OUT of the playoff race!
</item 44>

<item 45>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
So close again for the hosts!

22' | Josef takes a chance and it hits the post🤯#MIAvCIN | 0-0 pic.twitter.com/BbD0dWKnzP — Inter Miami CF (@InterMiamiCF) October 8, 2023

20th min: Josef Martinez's hold-up play creates a chance for a charging Benja Cremaschi, but he puts his driven effort wide.

14th min: Inter Miami have a very dangerous free-kick as Josef Martinez is bundled over from behind by Junior Moreno. The ball is shaded right of the middle
just inches outside the penalty area, and it'll be Facundo Farias to take with his fellow Argentine Lionel Messi on the bench. The floated delivery find the
head of a teammate, but the shot is weak and easily caught by Roman Celentano.

12th min: Chance, FC Cincinnati! WHAT A SAVE DRAKE CALLENDER!
</item 45>

<item 46>
Ten Hag responds to Carra: Man Utd have actually improved (Sky Sports, 2023-10-28T21:30:00+00:00)
"In high ball regains, we are a top of the Premier League. In the middle [of the pitch] ball regains, we are top. The pressing is very good. So that's not the
truth, what he [Carragher] is telling."

Please use Chrome browser for a more accessible video player FREE TO WATCH: Highlights from Sheffield United’s Premier League clash with Manchester United

In a fortnight where United have picked up three straight wins against Brentford, Sheffield United and FC Copenhagen, albeit via far from convincing
performances, Christian Eriksen said United still need to find their "balance and routines" this season.

Asked about those comments, Ten Hag said: "We are in the right direction. We have a way to go. I see positives but I see negatives.

"What Christian is referring to is we are not consistently in possession on the level where we can be. Like Arsenal away, the first 30 minutes in Bayern Munich
away. We should do this on a consistent basis.
</item 46>

<item 47>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
Officially the fourth time they've hit the woodwork, although this one wasn't quite as dramatic.

89th min: Lionel Messi draws a very contentious foul by Yuya Kubo whose tackle from behind looked clean but draws a whistle regardless. Messi's delivery from a
deep central position is floated in and headed out by Matt Miazga for a corner.

The ensuing set-piece is played short and eventually comes to Messi whose deep delivery is seeking the far corner but nervously tapped wide by Roman Celentano.
Eventually, a foul by Messi ends the chance and leaves Santiago Arias rolling around on the ground.

88th min: Two more changes for FC Cincinnati as Dominique Badji enters for Luciano Acosta, whose night is done a few minutes early despite trailing by a goal in
the Golden Boot race. Malik Pinto also comes on for Brandon Vazquez.
</item 47>

<item 48>
Ten Hag’s Manchester United stand up and die at club stuck in the past tense | Barney Ronay (The Guardian, 2023-12-12T23:53:03+00:00)
We remember Onana also diving out of the way of the ball in Istanbul. Casemiro’s red card, lost leads in Manchester, Marcus Rashford unfairly convicted of a
venomous stamp in Copenhagen, when frankly, he’s just not that kind of semi-interested footballer.

And yet with both group games blank at half-time United were still just one goal away here from going through to the last 16, which really would have made for
an excellent punchline. It wasn’t to be. For all their own flaws Bayern are basically a good version of whatever it is United are attempting to piece together.
Kimmich‑Goretzka‑Musiala is an A grade version of Amrabat‑McTominay‑Fernandes. Manuel Neuer is the thing Onana is trying so earnestly to be. Bayern actually did
go ahead and sign Harry Kane.

Harry Kane (centre) and his Bayern Munich teammates applaud fans after their Champions League victory at Old Trafford.
</item 48>

<item 49>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
Messi, who had missed the last four games due to injury, returned to play 35 minutes off the bench, but by the time he stepped on the pitch, Inter Miami’s early
dominance in the match had come and gone. Messi played a part, but he was unable to fully change the tide of the game.

Eventually, Alvaro Barreal’s 78th-minute goal ended any hope that Inter Miami had to complete a stunning playoff charge, and the defeat coupled with CF
Montreal’s big 4-1 victory over Portland means Inter Miami are officially out of the postseason running.

The Sporting News followed the Inter Miami vs. FC Cincinnati match live, providing score updates, commentary and highlights as they happened.

MORE: Inter Miami playoff scenarios before potential do-or-die match against FC Cincinnati

Inter Miami vs FC Cincinnati final score

Score Goal scorers Inter Miami 0 – FC Cincinnati 1 Barreal (78')

Kickoff: 7:39 p.m.
</item 49>

<item 50>
Ten Hag’s gamble pays off against Chelsea as McTominay steals show | Jonathan Liew (The Guardian, 2023-12-06T23:45:56+00:00)
Imagine what Manchester United could do if Erik ten Hag hadn’t already lost the dressing room. Yes, it’s been another of those weeks at Old Trafford: rancour,
rumour and recrimination, barbs in the press and barbs at the press, defeat at Newcastle followed by this stirring recovery against Chelsea, and the startling
realisation that United are now three points behind Manchester City. It’s still only Thursday, by the way.

Perhaps ultimately this win only buys Ten Hag a few days’ grace, a warm flume of goodwill that lasts only as long as it takes for Dominic Solanke to run through
on goal for Bournemouth on Saturday afternoon. Back in the grip of crisis, back in the now-familiar lexicon of surly unsourced stories about dressing room
discontent. Such is the way of things at football’s most reliable content provider. This beast must always eat.

But block out the noise for just a moment, as of course United cannot, and something interesting is happening here.
</item 50>
=== END ITEM id=8b4bcc7c4ff93ca4 ===
