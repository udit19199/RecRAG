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

This file has 2 items.

=== ITEM id=22512d64f834cda1 ===
Gold sentences and facts:
Sentence 0: 8:31 p.m.: This time, Jones is halted almost as soon as he picked up the handoff from Williams, getting brought down by JD Bertrand for a loss of four and giving the Fighting Irish the ball at their own 33.
  Fact 0.0: At 8:31 p.m., Jones was halted almost as soon as he picked up the handoff from Williams.
  Fact 0.1: JD Bertrand brought Jones down for a loss of four.
  Fact 0.2: JD Bertrand's tackle gave the Fighting Irish the ball at their own 33.
Sentence 1: While he got the ball with his tackle, he followed through with extreme force straight onto both of Sterling's legs, and referee Michael Oliver was sent to the monitor.
  Fact 1.0: A player got the ball with his tackle.
  Fact 1.1: That player followed through with extreme force straight onto both of Sterling's legs.
  Fact 1.2: Referee Michael Oliver was sent to the monitor.

Retrieved items:
<item 1>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
But the reality is that I've told those guys just compete against [Williams]. He's gonna make plays, he's a great football player, but be relentless in terms of
your effort, your attitude, how you attack that guy and to come up big with five turnovers is really impressive."

MORE: Watch college football live with Fubo (free trial)

Right from the start, it was cleat Notre Dame was going to make things hard on the reigning Heisman Trophy winner. Just four plays into the game, Williams
over-threw Lake McRee and Watts picked it off, returning it 38 yards to USC's 12 and setting Notre Dame up for a quick three-play scoring drive.

Midway through the third quarter, with Notre Dame leading 10-3, Williams again threw a pick to Watts, this time Watts nearly returned it to the end zone before
he was stopped at the USC 2. Audric Estime finished the job, scoring the first of two touchdowns to give USC the 17-3 lead.
</item 1>

<item 2>
Breaking down each VAR intervention from wild first half of Tottenham vs Chelsea officiated by Michael Oliver (Sporting News, 2023-11-06T22:06:19+00:00)
Chelsea have a THIRD goal disallowed as Sterling is offside 🤯 pic.twitter.com/brMes6qQQ7 — Mail Sport (@MailSport) November 6, 2023

Reece James avoids red card despite elbow to Destiny Udogie

While two Tottenham defenders escaped an early shower earlier in the match for incidents that could have potentially seen them off, Chelsea also had a player
avoid further punishment just before halftime.

Reece James caught Destiny Udogie in the face with a trailing elbow while challenging for a bouncing ball in the air. Referees have been strict with incidents
such as these, and it was surprising to see James get away with just a yellow card.

The incident was indeed reviewed, but the VAR official did not ultimately advise a check for Michael Oliver.
</item 2>

<item 3>
Bryce Harper 'Atta Boy' controversy, explained: Why Orlando Arcia's comments led to backlash, Alanna Rizzo rant (Sporting News, 2023-10-13T21:58:11+00:00)
"That's taking away from true reporters and true journalists. Where were you on the random Tuesday in April in Cincinnati when this team was playing in
Cincinnati? Where were you on a rain delay, and you have to sit in the press box for all of this time? It's ridiculous."

"And then some jackoff comes in at the end of the season that gets a credential, God only knows why. And the clubhouse is a sacred space." Alanna Rizzo went off
on Jake Mintz's clubhouse reporting on MLBN's "High Heat" Thursday. pic.twitter.com/6dooqeLPnh — Awful Announcing (@awfulannouncing) October 12, 2023

Rizzo's comments immediately drew heat from the baseball journalism world, including from Janes, who posted a thread defending Mintz. Janes reported that
cameras and recorders were recording, and that Arcia yelled the comments while they were recording and with more than a dozen reporters around.
</item 3>

<item 4>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
8:22 p.m.: Williams connects with Mario Williams right at the line of scrimmage to convert the third-and-4 at the USC 45.

8:21 p.m.: Jet sweep by Washington picks up 10 to the USC 35, following by a rush of six by Jones right up the middle. Trojans now have 47 yards on the ground
as they look to wake their offense up in the first half.

8:20 p.m.: USC will start its drive from its own 25.

8:16 p.m. Notre Dame scoring play: On a third-and-7, Hartman throws a short pass out to Mitchell Evans, who is stopped right away only for a gain of five. Notre
Dame is forced to settle for the 36-yard field goal, which Spencer Shrader successfully boots. Notre Dame 10, USC 3

8:14 p.m.
</item 4>

<item 5>
VAR apology list in Premier League: Updated list of PGMOL apologies for referee mistakes in English football (Sporting News, 2023-09-30T21:27:02+00:00)
Soon after Jones was sent off in the first half, Luis Diaz scored to put Liverpool 1-0 up despite their disadvantage, but the flag went up for offside. Replay
seemed to show that Diaz was onside, but VAR Darren England ended his check without even drawing lines, and the decision stood.

The PGMOL issued a statement after the match stating the goal should have stood.

Manchester United 1-0 Wolves: August 14, 2023

After Onana clattered into Kalajdzic in the box, O'Neil thought a penalty would certainly be awarded. Instead, the Wolves manager received a yellow card on the
sidelines for his protests.

PGMOL's Jonathan Moss did apologise for the mistake after the match, which O'Neil said he appreciated.

Tottenham 2-1 Brighton: April 8, 2023

Chief Refereeing Officer Howard Webb had to give to Brighton an apology after they were denied a penalty in their away trip to Tottenham.
</item 5>

<item 6>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
The Sporting News tracked updates and highlights from Saturday's Week 7 game between USC and Notre Dame.

USC vs. Notre Dame score

Q1 Q2 Q3 Q4 Final USC 3 3 7 7 20 Notre Dame 7 17 7 17 48

USC vs. Notre Dame results, highlights from Week 7 game

(All times Eastern)

Fourth quarter

10:51 p.m.: And that will do it. No. 21 Notre Dame demolishes No. 10 USC in a 48-20 win.

10:49 p.m.: Estime picks up a first down on back-to-back runs, and it's all over but the kneeling with two minutes left.

10:47 p.m.: With the Trojans down by 28 with 3:27 left, Williams is done for the day with Miller Moss coming into the game.
</item 6>

<item 7>
Notre Dame beat USC 48–20 on Oct. 14, 2023, after taking a 10–3 lead and capitalizing on turnovers, including Javontae Jean-Baptiste’s recovery of Quinten
Joyner’s fumble and Xavier Watts’ late return of Mario Williams’ fumble. In basketball, USC was 6–2 after an 89–76 loss to Gonzaga; Isaiah Collier averaged 17.3
points and 4.5 assists
</item 7>

<item 8>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
7:03 p.m.: Before the start of Saturday's game, be sure to read about Caleb Williams' legendary high school game between DeMatha and Gonzaga in 2018, which
helped put him on the map.

How to watch USC vs. Notre Dame

Date: Saturday, Oct. 14

Saturday, Oct. 14 Time: 7:30 p.m. ET

7:30 p.m. ET Location: Notre Dame Stadium, South Bend, Ind.

Notre Dame Stadium, South Bend, Ind. TV channel: NBC

NBC Live stream: Peacock, Fubo

The latest edition of the rivalry between USC and Notre Dame will be carried on NBC. The game will begin at 7:30 p.m. ET from Notre Dame Stadium in South Bend,
Ind. on Saturday, Oct. 14.

There will be several options to stream the game. The game can be found on Peacock or on Fubo, which offers a free trial.
</item 8>

<item 9>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
Billionaire entrepreneur Mark Cuban, who paid $1.8 million (approx.) in penalties on behalf of his team, the Dallas Mavericks, fondly remembered the former NBA
commissioner David Stern, on his death in January 2020. Stern came and instituted an anti-drug agreement and even banned All-Star player Michal Richardson for
life for drug abuse. The revitalized image of the NBA helped rake in the moolah from sponsors and made it more appealing to fans. He even went against the tide
to open up the Olympic basketball competition to NBA players resulting in the famous “Dream Team” of 1992. America has never failed to win a medal in the 19
Olympic basketball games that it has played since then.

ADVERTISEMENT Article continues below this ad

The NFL has had its fair share of, um, let’s say, “bumps” down the road as well.
</item 9>

<item 10>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
However, left guard Emmanuel Pregnon is called for offensive holding, bringing the play all the way back and making it a second-and-20 for the Trojans.

8:27 p.m.: Williams rewards the decision to go for it, as he keeps the ball on an option and picks up eight yards up to the Notre Dame 38.

8:25 p.m.: This time, Lloyd's going backwards as DJ Brown makes an impressive solo tackle to bring him down three yards behind the line of scrimmage. USC punts
the ball away, but Notre Dame is called for running into the kicker, which sets up a fourth-and-1. The Trojans will go for it.

8:24 p.m.: Williams tries to connect with Rice on a deep shot after off-setting penalties reset the downs, but the two can't connect. Lloyd picks up seven yards
bouncing out to the right and beating two defenders to move into Notre Dame territory.

8:22 p.m.
</item 10>

<item 11>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
: False start moves USC back again, the second false start penalty on this drive. Williams finds Jackson for eight yards, but it brings up a fourth-and-9 and
the Trojans' offense stays out there. Notre Dame calls a timeout.

10:28 p.m.: Williams evades several defenders before eventually getting sacked for a loss of two. He then fires an incompletion as USC faces another crucial
third-down, this one from 12 yards out.

10:26 p.m.: A rush for a loss of one and a false start penalty backed up USC inside its own 5. Williams picks up six yards to set up a third-and-9 at the 11. He
then connects with Jackson for a 10-yard pass up the middle to keep the drive going with just under seven minutes to play.

10:23 p.m.: The past two special teams play have been dynamic, but this one is stopped up short as Branch is tackled at the USC 20.
</item 11>

<item 12>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
Notre Dame 17, USC 3

8:42 p.m.: Williams throws his second interception of the game, trying to find Singer but instead hitting Watts again in double coverage for Watts' second pick
of the game after the ball was tipped at the line. He had one interception all season, and now has thrown two, both to Watts.

8:40 p.m.: Williams finds Rice on a crossing route, but he drops the pass. The next play, Williams fires a quick pass to Branch in the slot, and he takes the
ball up 10 yards for the first down to the 16.

8:36 p.m.: Branch returns the USC punt up to the Trojans' 25 for 12 yards. A holding penalty brings the ball all the way back to the USC 6.

8:35 p.m.: Estime picked up four yards on the ground to start the drive, but Hartman missed a deep shot to Faison on the second-down play.
</item 12>

<item 13>
USC and Notre Dame met at Notre Dame Stadium in South Bend on Oct. 14, 2023, with kickoff at 7:30 p.m. ET on NBC; streaming was available via Peacock and Fubo.
Early in the second quarter, Notre Dame led 7–3. USC’s drive reached the Irish 8-yard line before stalling, and Denis Lynch made a 25-yard field goal. A 12-yard
catch by Michael Jackson and a personal-foul penalty
</item 13>

<item 14>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
7:37 p.m.: Williams fires a strike to Brendan Rice for a pickup of 11 yards to pick up the first down, but he then over-shoots Lake McRee and is picked off by
Xavier Watts. Watts takes the ball all the way back to the USC 12.

7:35 p.m.: First offensive play of the game is a run up the middle by MarShawn Lloyd, but he picks up just a yard. Caleb Williams scrambles on the next play,
and gets out of bounds for no gain.

7:35 p.m.: USC will start with the ball at the 25.

7:29 p.m.: Just about time for the start of USC-Notre Dame. The stadium is dark as the fans welcome the Fighting Irish to the field.

7:03 p.m.
</item 14>

<item 15>
Notre Dame dominated USC, winning 48–20 at Notre Dame Stadium on Oct. 14, 2023. Sam Hartman and Audric Estime helped build a 24–6 halftime lead, while the Irish
defense disrupted Caleb Williams with sacks and an interception. Chris Tyree added a 15-yard touchdown run. USC rallied to 31–20 late, but Notre Dame’s Price
returned the kickoff 99 yards for a touchdown, restoring control.
</item 15>

<item 16>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
From Colin Kaepernick taking a knee during the national anthem to protest against racism, to domestic violence by players, to the Deflategate and Bountygate
scandals. But there have been bigger crises as well. The Union of Concerned Scientists accused the NFL of trying to intimidate scientists studying the link
between CTE and pro football. The NFL is already way past other leagues in terms of revenue, and now with the pivotal shift in its strategy, “America’s favorite
pastime” is on its way to world domination.

ADVERTISEMENT Article continues below this ad

Editorial Disclaimer: The views expressed are those of the author and do not necessarily reflect the views of EssentiallySports.

Watch This Story: Will Patrick Mahomes Eclipse Tom Brady as the NFL Goat? Travis Kelce Responds
</item 16>

<item 17>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
The October 1 matchup between the Chiefs and the Jets drew 27 million viewers. And became the most-watched Sunday TV show since the last Super Bowl! And the
last Super Bowl had an actual concert by Rihanna.

Revealed: The Dark Side Of Pat McAfee & Why Rob Gronkowski Is In The Firing Line

Kaepernick, who? Deflategate, what? In the media frenzy surrounding the two lovebirds, other issues get thrown out of the window. How can fans forget that the
NFL is also organizing games outside the American borders with a view to garnering international appeal? The NFL has scheduled 5 games abroad this season. It is
also addressing the concussion controversies. It recently added both new concussion rules and a new $100 million initiative called “Play Smart, Play Safe,” to
make the sport safer for players. And all the effort is showing.
</item 17>

<item 18>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
Jones then rushes for three yards.

7:45 p.m.: Austin Jones picks up just five on the first-down carry, but on the second-down play, Notre Dame's Benjamin Morris is called for defensive holding on
a pass attempt, giving USC the first down up to the 34.

7:44 p.m.: Zachariah Branch returns the kickoff out to the USC 19.

7:39 p.m. Notre Dame scoring play: The Fighting Irish are on the board first. Sam Hartman drops back and fires a pass to a leaping Gi'Bran Payne, who
back-pedals into the end zone for the 4-yard touchdown. Notre Dame 7, USC 0

7:39 p.m.: Back-to-back runs by Audric Estime pick up eight yards to set up a third-and-2.

7:37 p.m.
</item 18>

<item 19>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
He picks up five yards on successive carries to bring up a third-and-5.

Third quarter

10:05 p.m.: Estime ends the third quarter with an impressive run to the left, hitting the hole and ultimately being brought down at the Notre Dame 21 by Zion
Branch after a gain of 14.

10:04 p.m.: False start backs USC up before the punt. The punt from Eddie Czaplicki is still a good one as it goes out of bounds at the Notre Dame 7 with eight
seconds left in the third quarter.

10:03 p.m.: Notre Dame lets Williams have the 10-yard completion to Jackson on a wide receiver screen, but it will still bring up a Trojan punt.

10:02 p.m.: Notre Dame's defensive line gets to Williams again, this time it's Rylie Mills and Nana Osafo-Mensah bringing Williams down for a loss of eight, and
USC is backed up all the way to a third-and-28.
</item 19>

<item 20>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
The hardcore football fans are pretty much done with the NFL harping about Travis Kelce and Taylor Swift. Reality TV star Rachel Lindsay, a longtime NFL fan,
recently slammed the “obnoxious” coverage, highlighting the “exhausting” uptick in Swifties obsessing over football. But that’s just one example of how fans are
finding this fixation a little too disrespectful towards the sport.

America’s Favorite Video Today

From the league’s humble beginnings in 1920 to the $18 billion juggernaut that it is today, the ride has been rocky with more than just a few small bumps along
the road. But with the ambitious target that NFL Commissioner, Roger Goodell, has set for 2027, is there a new strategy in the 104-year-old league’s master plan
to dominate the world sporting scene?

Why the ‘Traylor’ saga will be the key to Roger Goodell’s $27 billion target?
</item 20>

<item 21>
VAR apology list in Premier League: Updated list of PGMOL apologies for referee mistakes in English football (Sporting News, 2023-09-30T21:27:02+00:00)
Referees once again took the headlines on the opening matchday of the 2023/24 Premier League season following an incorrect VAR decision in Manchester United's
fixture against Wolves.

Gary O'Neil's side were denied a late penalty after a foul from Andre Onana on Sasa Kalajdzic. Despite a long VAR check, Wolves were not given the spot-kick in
injury time and lost the match 1-0.

Fans watching the game were in disbelief when the call was made, and similar incidents have happened since, including against United. Bruno Fernandes said he
would wait for an apology — one that never arrived — after Cristian Romero was not punished for handball in the Red Devils' 2-0 loss to Tottenham, and plenty of
onlookers debated the penalty won by Marcus Rashford in United's subsequent comeback win at home to Nottingham Forest.
</item 21>

<item 22>
Breaking down each VAR intervention from wild first half of Tottenham vs Chelsea officiated by Michael Oliver (Sporting News, 2023-11-06T22:06:19+00:00)
This passage of play was not reviewed by VAR. It's unclear exactly why, but an assumption can be made that the VAR official was likely not aware of the incident
until play had already restarted, at which point he cannot intervene. Those incidents have to be caught before play restarts, which is extremely difficult to do
as the game continues to flow.

🚨| Romero intentionally kicks Colwill but VAR have not checked it. pic.twitter.com/VCfMjmYEWR — CentreGoals. (@centregoals) November 6, 2023

Raheem Sterling goal disallowed

Chelsea were the next to see a goal chalked off, as Raheem Sterling's 21st minute equaliser was nullified on review. The decision came as Sterling's initial
effort, blocked by Pedro Porro, deflected straight back onto the arm of the Chelsea forward.
</item 22>

<item 23>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
USC's defense held Notre Dame to just 251 total yards of offense, 51 fewer than the offensive yards by the Trojans. Notre Dame was only three-for-10 on third
down compared to six-of-13 by USC. But a 5-0 turnover margin will be difficult for any team to overcome, and it frequently helped Notre Dame have only a short
field to work with. The Fighting Irish, on average, started drives at their own 47, while the Trojans began drives on average at their own 28.

Watts made the headline-grabbing plays, but a massive part of the Fighting Irish's defensive success came in the trenches. The defensive line by Notre Dame
tallied six sacks of Williams and three more hits as it frequently pressed the Trojan quarterback. Williams finished the game just 23-for-37 with 199 passing
yards with one passing touchdown and three picks.

The Sporting News tracked updates and highlights from Saturday's Week 7 game between USC and Notre Dame.
</item 23>

<item 24>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
Revisiting the NBA caricature back in time, the New York Knicks became the first all-Black team in 1979. But their fans made their disapproval very apparent.
“It wasn’t so much New York attitudes, but fans around the league let you know how they felt about you as an opponent and as a Black man as well,” Knicks star
Earl Monroe told Newsday.

USA Today via Reuters May 15, 2021; San Antonio, Texas, USA; Phoenix Suns forward Torrey Craig (12) and San Antonio Spurs forward Keldon Johnson (3) fight for
loose ball as Suns guards Devin Booker (1) and Chris Paul (3) look on in the third quarterat AT&T Center. Mandatory Credit: Scott Wachter-USA TODAY Sports

We could list out all the scandals, fights, and controversies here, but you get the idea.
</item 24>

<item 25>
Breaking down each VAR intervention from wild first half of Tottenham vs Chelsea officiated by Michael Oliver (Sporting News, 2023-11-06T22:06:19+00:00)
📸 - The official VAR image, offside! No 2-0! pic.twitter.com/Md6DIzmAVe — 𝐀𝐅𝐂 𝐀𝐉𝐀𝐗 💎 (@TheEuropeanLad) November 6, 2023

Destiny Udogie escapes red card for bad tackle

Tottenham were lucky to remain with 11 players in the 18th minute, as Destiny Udogie went in with a horrible two-footed tackle on Raheem Sterling out wide.

Udogie would see yellow initially from Michael Oliver, but there was a subsequent VAR check to review for a possible red card, and for good reason. Udogie's
tackle was extremely dangerous, as he lunged in with a leg-breaker.

Ultimately, the Tottenham defender would escape without further punishment for one reason: he missed.
</item 25>

<item 26>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
$28 billion. And just like that, their target will be met.

USA Today via Reuters NFL, American Football – Taylor Swift reacts while sitting next to Donna Kelce watching the Kansas City Chiefs vs Chicago Bears game
during the first half at GEHA Field at Arrowhead Stadium, Kansas City, Missouri, USA | Image Credits: Denny Medley-USA TODAY Sports/Reuters

And while analysts like Stephen A. Smith may go around telling people they should be embarrassed of themselves for getting so invested in someone else’s
relationship, it is good business for the NFL. TMZ reported that #87’s jersey sales skyrocketed 400% and his Instagram followers by 276%. Yahoo Finance reported
a 53% rise in viewership among teen girls. Who would have thought in their wildest dreams that the NFL would manage to rope in this part of the population? The
October 1 matchup between the Chiefs and the Jets drew 27 million viewers.
</item 26>

<item 27>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
Notre Dame 10, USC 3

8:14 p.m.: Make it back-to-back plays as Faison is handed the ball on a reverse, fooling the USC defense, and freeing up space down the right sideline to move
up 16 yards to the UCS 26.

Big gain for @NDFootball with the reverse!



📺: NBC & Peacock pic.twitter.com/WJ2scejhXs — NBC Sports (@NBCSports) October 15, 2023

8:13 p.m.: The Fighting Irish kick off the second quarter with a big play, with Chris Tyree catching a short pass and taking it up the field 16 yards behind a
few blockers to pick up the first down and move up to the Notre Dame 42.

First quarter

8:09 p.m.: Jeremiyah Love loses a yard, but Hartman helps pick it back up and more with a completion out to Jordan Faison to pick up seven.
</item 27>

<item 28>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
In a game with names like Caleb Williams, Sam Hartman, Zachariah Branch and Audric Estime, it felt like there might be no more room for anyone else to play the
role of hero.

Enter Xavier Watts. The Notre Dame safety was a wrecking ball against Williams and the USC offense, picking off Williams twice, forcing a fumble and taking
another fumble in for a score. Williams finished the contest with arguably the worst game of his career as No. 21 Notre Dame rode the crucial turnovers and a
relentless pass-rush to an overwhelming 48-20 win at home against No. 10 USC.

"I think the entire team was hungry," Notre Dame coach Marcus Freeman said after the game. "We had a sour taste in our mouth. But the reality is that I've told
those guys just compete against [Williams].
</item 28>

<item 29>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
9:32 p.m.: Tyree returns the punt two yards up to the Notre Dame 25, where the Fighting Irish will begin their drive.

9:31 p.m.: USC goes three-and-out quickly, with Williams throwing an incompletion, a pass for a loss of four and another incompletion. Trojans still looking
lost on offense.

9:29 p.m.: Branch boots the 50-yard punt, but he's able to hop back on it and ensure USC retains possession. The Trojans will begin the drive from their own 30.

9:28 p.m.: Evans was injured on the play, and though he was able to walk off the field, he had to go to the blue tent. Hartman then throws a short pass to
Holden Staes for three and misses him on the third-down try, forcing out the punting unit after a three-and-out.

9:26 p.m.
</item 29>

<item 30>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
Holding on USC backs the Trojans up 10 yards to the 10.

10:21 p.m. Notre Dame scoring play: Well, that didn't take long for the Fighting Irish to respond. Price goes 99 yards, racing past the Trojans through the
middle and cutting left before going all the way for the touchdown. Notre Dame 38, USC 20

10:17 p.m. USC scoring play: Williams finally picks up his first passing touchdown of the game, dancing in the pocket before connecting with Rice in the end
zone for the score. That makes it an 11-point game with 9:04 left. Notre Dame 31, USC 20

10:15 p.m.: USC leaning on its running game to start the drive, with Jones picking up eight yards combined on his two carries to set up a third-and-2 from the
Notre Dame 10.
</item 30>

<item 31>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
9:01 p.m.: Williams fires a strike to a streaking Washington, who then takes it 14 yards for a first down to the Notre Dame 25. Williams is then pressured and
has to throw the ball away.

9 p.m.: USC runs the ball for four yards up the middle to bring up a third-and-3, and is now forced to burn its last timeout with 30 seconds left in the half.

8:57 p.m.: Back-to-back big plays by the Trojans, with Williams first hitting Washington for nine, then hitting Mario Williams for a pickup of 20. He then
scrambles for three yards as USC uses a timeout with 39 seconds left. USC has a second-and-7 from the Notre Dame 43.

8:56 p.m.: USC will start the drive at the 25 after a touchback.

8:54 p.m.
</item 31>

<item 32>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
He tries to find Evans up the middle, but Christian Roland-Wallace swats the ball out of Evans' hands to force the three-and-out.

8:31 p.m.: This time, Jones is halted almost as soon as he picked up the handoff from Williams, getting brought down by JD Bertrand for a loss of four and
giving the Fighting Irish the ball at their own 33.

8:31 p.m.: Jones is stopped a yard short on the third-down run, and the Trojans again face a fourth-and-1. The offense stays out on the field.

8:30 p.m.: Branch shows off his explosiveness, blazing ahead for 17 yards to set up a much more manageable third-and-3 at the Fighting Irish 31.

8:28 p.m.: Following an incompletion, Williams appeared to score a 38-yard rushing touchdown to tie the game at 10.
</item 32>

<item 33>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
8:50 p.m.: This has been a half to forget for Williams. He again throws a pass into double coverage, and is again picked off, this time by Morrison.

There's just something special about 2️⃣0️⃣ in prime time 🤩#GoIrish☘️ pic.twitter.com/uzKZ40XseE — Notre Dame Football (@NDFootball) October 15, 2023

8:48 p.m.: Williams connects with Mario Williams for 10 yards and a first down after missing Washington on a deep ball to start the drive. He then has to throw
the ball away after he gets chased in the backfield by Bertrand.

8:43 p.m. Notre Dame scoring play: Estime makes 'em pay, plowing ahead for two yards and the touchdown to immediately cash the interception in to seven points.
Notre Dame 17, USC 3

8:42 p.m.
</item 33>

<item 34>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
9:26 p.m.: Hartman opens the drive with a play-action deep shot out to Evans, but the pass was broken up by Roland-Wallace, the second time he's defended a pass
out to Evans.

9:25 p.m.: The third quarter is under way, with Notre Dame beginning its drive at the 22 after a 17-yard return from Ford.

Second quarter

9:03 p.m. USC scoring play: The Trojans make the most of the defensive miscue and forced timeout and boot a 48-yard field goal to at least get closer, but this
has been a disastrous half for the Trojans. Notre Dame 24, USC 6

9:02 p.m.: This Notre Dame defense continues to get after Williams, with Boubacar Traore sacking the quarterback for a loss of six. USC tries to snap the ball
with several Notre Dame defenders in the backfield, but Marcus Freeman gets a timeout in time to prevent the penalty.
</item 34>

<item 35>
Breaking down each VAR intervention from wild first half of Tottenham vs Chelsea officiated by Michael Oliver (Sporting News, 2023-11-06T22:06:19+00:00)
Chelsea were given a penalty and Tottenham went down to 10 men. #TOTCHE pic.twitter.com/sOzTrxgBzm — NBC Sports Soccer (@NBCSportsSoccer) November 6, 2023

Watch in UK:

"AMID FRENZY AND FURY!" 🤯



Cole Palmer levels for Chelsea as Cristian Romero sees red! 🟥 pic.twitter.com/1oULwk1uOP — Sky Sports Premier League (@SkySportsPL) November 6, 2023

Nicolas Jackson goal disallowed for offside

Chelsea would see a third goal of the half disallowed as Nicolas Jackson put the ball in the net on 37 minutes but Raheem Sterling was offside in the buildup
just past the midfield stripe. There's very little argument to be had here, and the game played on.

While it was a decision that featured little, if any, controversy, it added to the mayhem of the half and contributed to the game's overall narrative.
</item 35>

<item 36>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
8:54 p.m. Notre Dame scoring play: Estime powers ahead from a yard out, and the Fighting Irish are dominating the Trojans. Just 1:30 left to play in the first
half. Notre Dame 24, USC 3

8:52 p.m.: Back-to-back runs by Estime for five and eight yards sets up Notre Dame at the USC 1 with a first-and-goal.

8:51 p.m.: Now Hartman's putting his legs to work, scrambling for 12 yards to the right side to set up a first-and-10 at the USC 4.

8:50 p.m.: Hartman responds to the pick by throwing a perfect deep pass to Flores, dropping the ball in his hands 24 yards out along the sideline to move up to
the USC 26.

8:50 p.m.: This has been a half to forget for Williams.
</item 36>

<item 37>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
8:01 p.m.: Singer makes a 13-yard catch, but he's called for pushing off Morrison and is flagged for offensive pass interference, backing the Trojans up to the
Notre Dame 39 and bringing up a first-and-25.

8 p.m.: Jones picks up three on the ground, then Williams dumps the pass off to Zachariah Branch, who races up for a pick up of seven yards for another first
down.

7:58 p.m.: Williams fires a strike up the middle to Dorian Singer to the Notre Dame 35 following a pickup of one on the ground by Jones, and the Trojan offense
is rolling.

7:56 p.m.: Williams is flushed out of the pocket and scrambles for a gain of 11. Notre Dame is called for a defensive holding penalty on the play as well that
adds to it for the Trojans, who have now moved all the way up to the Notre Dame 46.

7:54 p.m.
</item 37>

<item 38>
Breaking down each VAR intervention from wild first half of Tottenham vs Chelsea officiated by Michael Oliver (Sporting News, 2023-11-06T22:06:19+00:00)
Despite initially appearing to count, the offside flag was raised extremely late, with the assistant referee determining, after a moment to think, that Nicolas
Jackson was interfering with play from an offside position.

Yet that was just the beginning of the saga. With the goal disallowed, a VAR review began for a penalty as Cristian Romero swung wildly into the shins of Raheem
Sterling. While he got the ball with his tackle, he followed through with extreme force straight onto both of Sterling's legs, and referee Michael Oliver was
sent to the monitor.

After a few looks, Oliver produced a straight red card for Romero's tackle and awarded Chelsea a penalty, which Cole Palmer dispatched to even the scoreline at
1-1.

Watch in USA:

After Chelsea had a goal from Moises Caicedo disallowed due to offside, Cristian Romero was given a red card following a challenge on Enzo Fernandez.
</item 38>

<item 39>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
The second quarter will begin with Notre Dame on a third-and-4.

8:07 p.m.: Notre Dame will begin its drive at its own 36 after Devyn Ford returned the kickoff 28 yards.

8:04 p.m. USC scoring play: Three short plays by the Trojans, and the offense stalls at the Notre Dame 8, bringing up a fourth-and-5. Denis Lynch drills the
25-yard field goal to put USC on the board. Notre Dame 7, USC 3

8:02 p.m.: Michael Jackson catches a pass from Williams and heads up 12 yards, but Morrison is called for a personal foul that moves USC all the way up to the
Notre Dame 13 and gives the Trojans an automatic first-and-10.

8:01 p.m.
</item 39>

<item 40>
Notre Dame dominated USC in the Oct. 14, 2023, Week 7 game, building a 10–3 lead on a 36-yard Spencer Shrader field goal before pulling away to win 48–20. USC
showed brief first-half rushing progress, but Quinten Joyner later fumbled and Notre Dame’s Javontae Jean-Baptiste recovered at the USC 36. Late, Xavier
Watts—already with two interceptions—returned Mario Williams’ fumble for
</item 40>

<item 41>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
However, the NFL does not just want to stop at $18 billion. It wants to become a $27 billion league in 4 years. But it must address a few skeletons in its
closet before reaching that goal.

If you were around in the 1970s (that would make you at least 50 years old today), you would know that the NBA did not have the mass appeal that it enjoys now.
With average game attendance hovering around 8,000 a game, it was one of the darkest periods of the basketball league. Drug abuse, brawls on the hardwood court
that sometimes spilled over onto coaches and players – it wasn’t a pretty sight. As reported in the Washington Post, even though there are no reliable figures
on cocaine use by players, “estimates by people in the game range from 40 percent to 75 percent.”
</item 41>

<item 42>
The article catalogs PGMOL apologies for major Premier League refereeing/VAR errors. In 2023, Wolves were wrongly denied a late penalty after Onana fouled
Kalajdzic; Liverpool’s Luis Diaz had a valid goal disallowed for offside against Tottenham, which PGMOL called a “serious human error.” Earlier cases included
Brighton’s denied penalty and wrongly disallowed goal, Arsenal’s Brentford offside error, and mistakes affecting Forest, Villa, Arsenal, Palace, West Ham
</item 42>

<item 43>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
9:42 p.m.: Trading PI calls, as now Notre Dame is penalized for pass interference after Williams tried to find Rice on a deep shot down the middle. Morrison is
called for the penalty, his third of the night. USC moves back to its own 43.

9:40 p.m.: USC is called for its second offensive pass interference penalty, with Mario Williams being flagged after a 10-yard catch by Washington. The Trojans
will now have a first-and-25.

9:37 p.m.: Another short pass by Hartman, and Calen Bullock makes a great open-field play to tackle Ford after just a yard. Notre Dame punts, and Branch returns
it 21 yards up to his team's 43.

9:36 p.m.: Faison manages to get a yard on a short pass, then Love picks up four on the ground to set up a third-and-5 at the Notre Dame 30.

9:32 p.m.
</item 43>

<item 44>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
7:54 p.m.: USC will begin its next drive at its own 33 with 6:38 left in the first quarter.

7:53 p.m.: The Fighting Irish will be forced to punt the ball away after Estime rushed for only a yard and Hartman's next pass was incomplete out to Rico Flores
Jr.

7:51 p.m.: Estime fights his way a yard past the first-down marker for a pickup of 11 to kick off Notre Dame's drive. He then catches a pass for four yards to
set up a second-and-6.

7:47 p.m.: The Trojans get the connection between Williams and Tahj Washington, but the wide receiver is stopped three yards shy of the first-down marker to
bring out the punting unit. Notre Dame fair catches the punt at its own 14.

7:46 p.m.: Following a rush of four by Williams, USC is called for a snap infraction to bring up a second-and-11.
</item 44>

<item 45>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
9:45 p.m. USC scoring play: The Trojans have their first touchdown of the evening, as after a rush by Williams for four yards, Lloyd carves through the left
side of the defense off a pitch from Williams and breaks loose for a 31-yard touchdown. Notre Dame 24, USC 13

9:44 p.m.: Williams bails USC out of another second-and-long, finding McKree up the middle and on the run, allowing him to move up for 21 to pick up the first
down.

9:43 p.m.: Impressive play by Branch just to get back to the line of scrimmage after a reverse. Williams then connects with Singer on a pass down the right
sideline, and Singer darts up for a gain of 11. But the Trojans give that yardage nearly all the way back after he was sacked for a loss of 10.

9:42 p.m.
</item 45>

<item 46>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
The Trojans start their drive with a 10-yard run by Quinten Joyner. Joyner fumbles the ball on the next play, and it is recovered by Notre Dame's Javontae
Jean-Baptiste at the USC 36.

10:46 p.m.: USC will start the drive at its own 25.

10:44 p.m. Notre Dame scoring play: It continues to get worse for Notre Dame. Mario Williams loses a fumble after a three-yard reception, and Watts, who had
already intercepted two passes, scoops up the ball and takes it into the end zone. Notre Dame 48, USC 20

10:43 p.m.: The Notre Dame special teams again halt Branch early on his return, stopping him at the USC 17.

10:39 p.m. Notre Dame scoring play: Shrader kicks the 23-yard field goal to push the lead to 21, a full three touchdowns, with 3:40 left.
</item 46>

<item 47>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
10:01 p.m.: Williams finds Jackson open right over the middle for 10 yards and the first down. The Trojans keep the up-tempo moving, but he is sacked for a loss
of eight by Marist Liufau, dropping him back to the USC 44.

9:59 p.m.: A batted pass and a rush for four by Lloyd bring up a third-and-6 for the Trojans from their own 32. Notre Dame uses its first timeout of the half
before the Trojans can get that third-down play off.

9:58 p.m.: Williams comes out of the gate firing, hitting Washington on the sideline at the 38 for 13 yards and a first down.

9:58 p.m.: USC will start at its own 25.

9:53 p.m. Notre Dame scoring play: Hartman uncorks a deep ball down the middle of the field and finds the speedy Tyree on the run.
</item 47>

<item 48>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
He then rushes up the middle for three to set up a first-and-goal at the 7.

10:13 p.m.: An explosive punt return from Branch, who dances around the field and burns down the left sideline, being stopped only by the punter at the Notre
Dame 18 to prevent a touchdown. USC ball with 11:13 left to play, with Notre Dame leading by 18.

10:12 p.m.: Notre Dame picks up just a yard, then Jadarian Price is tackled for no gain. Hartman fires an incomplete pass, and the Fighting Irish will have to
punt.

10:10 p.m.: Notre Dame converts the third down with Hartman firing a quick strike to Staes for seven yards up to the Fighting Irish 33.

10:09 p.m.: The start of the fourth quarter looks like a lot like most of the second half so far: back-to-back runs by Estime.
</item 48>

<item 49>
Breaking down each VAR intervention from wild first half of Tottenham vs Chelsea officiated by Michael Oliver (Sporting News, 2023-11-06T22:06:19+00:00)
Ultimately, the Tottenham defender would escape without further punishment for one reason: he missed. Just like Kai Havertz of Arsenal earlier this weekend, who
also remained on the pitch against Newcastle for a similar incident, Udogie's tackle would not reach the necessary threshold for a straight red as he did not
make full contact with Sterling.

NBC commentator Jon Champion, who has real-time access to the VAR communication, said that the review ultimately determined the tackle was an "upper-level
yellow card" that didn't quite meet the qualifications for a red.

Cristian Romero next to avoid straight red card despite review

Just four minutes later, another Tottenham defender would again get away with just a booking despite a VAR review for a possible red card.

Cristian Romero, often criticised for his reckless nature, had a kick-out at Levi Colwill in the 22nd minute behind the play while laying on the ground. He
kicked Colwill right in the calf, but no action was taken.

This passage of play was not reviewed by VAR.
</item 49>

<item 50>
The material compiles Sporting News and CBS Sports coverage across sports. It contrasts the NBA’s Christmas audience (4.27 million average) with the NFL’s
record Thanksgiving average (34.1 million), noting preference determines which tradition is “better.” Most items offer 2023 NFL fantasy, DFS, betting, and
lineup advice: rankings, start/sit calls, picks, props, and player stacks, shaped by matchups, injuries, bye weeks, and scoring rules. Other coverage previews
bowl games and
</item 50>
=== END ITEM id=22512d64f834cda1 ===

=== ITEM id=242162e880ffb5ef ===
Gold sentences and facts:
Sentence 0: The company did accomplish that goal, but in doing so, it inadvertently and profoundly changed how the internet looked.
  Fact 0.0: The company accomplished its goal.
  Fact 0.1: In doing so, the company inadvertently and profoundly changed how the internet looked.
Sentence 1: In our last roundup, we learned how Google spent $26.3 billion in 2021 making itself the default search engine across platforms and how Google tried to have Chrome preinstalled on iPhones.
  Fact 1.0: Google spent $26.3 billion in 2021 making itself the default search engine across platforms.
  Fact 1.1: Google tried to have Chrome preinstalled on iPhones.
  Fact 1.2: The earlier roundup described these Google actions.
Sentence 2: The case, filed by Arkansas-based publisher Helena World Chronicle, argues that Google “siphons off” news publishers’ content, their readers and ad revenue through anticompetitive means.
  Fact 2.0: The case was filed by Arkansas-based publisher Helena World Chronicle.
  Fact 2.1: The case argues that Google "siphons off" news publishers' content.
  Fact 2.2: The case argues that Google siphons off news publishers' readers.
  Fact 2.3: The case argues that Google siphons off news publishers' ad revenue.
  Fact 2.4: The case argues this is done through anticompetitive means.

Retrieved items:
<item 1>
The people who ruined the internet (The Verge, 2023-11-01T13:00:00+00:00)
Ray seemed like the most reasonable person I had spoken to so far. Sure, she called herself a “thought leader,” and yes, sure, she had changed her last name to
improve her personal branding by more closely associating herself with her grandmother’s uncle, the artist Man Ray. Maybe some people would say that’s the kind
of absurd behavior that merits being attacked by an alligator, but I was beginning to come down on the side of the SEOs, who seemed to have a lot less agency
than I’d first imagined.

Google had started with a noble cause: trying to make the internet easier to navigate at scale. The company did accomplish that goal, but in doing so, it
inadvertently and profoundly changed how the internet looked. The problem lay in Google trying to be an objective and neutral arbiter of an information
landscape that was meant to pretend it did not exist. You cannot design a free, automated system to help people find information without some people trying to
game that system.
</item 1>

<item 2>
The people who ruined the internet (The Verge, 2023-11-01T13:00:00+00:00)
Ray reassured me that I was not crazy. Google results today do feel different from how they felt just five or six years ago for two major reasons. The first was
Google’s response to the disinformation panic around the 2016 election, which involved questioning the notion that the most reliable information could be chosen
by a form of popularity, meaning how many links a site received from other sites. As a result, the algorithm seemed to change its approach to links, especially
when it came to news and sites offering legal, financial, or health advice, and instead paid more attention to what Google came to call E-E-A-T: experience,
expertise, authoritativeness, and trustworthiness.

“E-E-A-T has had a pretty big impact on what types of results you see,” Ray told me. She’s done extensive (and fascinating) research around how certain sites
have fared under these new guidelines: Urban Dictionary, down! Mayo Clinic, up! Some people consider EEAT part of what’s making results better than ever.
</item 2>

<item 3>
The people who ruined the internet (The Verge, 2023-11-01T13:00:00+00:00)
He speculated that the company didn’t want the public to think too hard about how search works because that awareness “encourages regulators and makes people
realize, ‘Oh, there’s a lot of money here.’”

There has always been advertising and polemics from cranks, scammers, and liars. But now we see this stuff surfacing alongside truth, and we can’t tell the
difference. We move through our lives with a greater sense of distrust and fear and insecurity. At the end of the day, it’s Google’s world, and the SEOs are
only living in it.

And as much as I might hate the way the SEOs who don’t follow Google’s rules have altered my online experience, the reality is that most people running a
company will break whatever rules they are able to get away with breaking.
</item 3>

<item 4>
The people who ruined the internet (The Verge, 2023-11-01T13:00:00+00:00)
Looking back on all that had changed around what first attracted people to Google, from the introduction of ads to the efforts to keep users within the universe
of Google products, this seemed to be the last straw.

The second major reason why Google results feel different lately was, of course, SEO — specifically, the obnoxious-kid-refusing-to-behave-in-class kind of SEO.

“SEO that goes against Google’s guidelines, it’s not new,” Ray explained. A decade ago, it used to be called “black hat” SEO, in comparison to the search
engine-approved “white hat” tactics. And Google has, as Sullivan and many SEOs told me, gotten better over time at catching SEOs playing tricks on the
algorithm.
</item 4>

<item 5>
The people who ruined the internet (The Verge, 2023-11-01T13:00:00+00:00)
You can’t just be the most powerful observer in the world for two decades and not deeply warp what you are looking at.

For the past 25 years, the internet as we know it has been almost entirely defined and controlled by Google. What the SEOs do matters for all of us on a daily
basis, distorting how we perceive the world in ways we can hardly begin to imagine or understand. Yet any money that any SEO has made is a fraction of a crumb
compared to Google’s 10-layer cake. The company brings in hundreds of billions of dollars a year, profits that skew Google’s choices and priorities. As Google’s
founders wrote back in 1997: “we expect that advertising funded search engines will be inherently biased towards the advertisers and away from the needs of the
consumers.”

At the end of the day, it’s Google’s world, and the SEOs are only living in it

There’s a reason why most countries around the world have libraries that are public institutions: information that is controlled by a private business will
always be subject to that business’s bottom line.
</item 5>

<item 6>
The people who ruined the internet (The Verge, 2023-11-01T13:00:00+00:00)
Some people consider EEAT part of what’s making results better than ever. Others see it as a form of censorship, disproportionately affecting right-wing
perspectives. Not every search query takes EEAT into account; Google has described heightened concern over sites that could impact safety, happiness, and the
ability to be an informed citizen. But the point that really hit me was that for certain kinds of information, Google had undone one of the fundamental elements
of what had made its results so appealing from the start. Now, instead of wild-west crowdsourcing, search was often reinforcing institutional authority.

You can’t just be the most powerful observer in the world for two decades and not deeply warp what you are looking at

This felt complicated at best. When it comes to health and wellness, for example, quackery is often in the eye of the beholder. Everyone knows someone who has
struggled with the limits of Western medicine. So much of the original draw of the internet was the opportunity for outlier voices to be heard alongside
established experts and elites.
</item 6>

<item 7>
Is Google Search better than the rest? And is that fair? (The Age, 2023-10-22T18:00:00+00:00)
The question remains, why do users prefer Google? And if the answer, as Walker says, is that Google is simply better, the question becomes whether that’s down
to its scale, its longevity, its ubiquity and all the user data it sucks up, which no other company could possibly match.

For the US, which has to prove that Google somehow broke the law to achieve the status quo, this legal case could be an uphill battle. But for the rest of us,
it offers a rare opportunity for some insight into what the tech giant does with its enormous market share. Is it still focused on being the best? Or, as has
been alleged, does it use its ubiquity to squeeze us for money even at the expense of product quality? How ‘organic’ are Google’s results? This month, Wired
posted an opinion article by lawyer and privacy advocate Megan Gray, which alleged that Google had accidentally revealed during the trial that it manipulates
people’s search queries for maximum ad revenue.
</item 7>

<item 8>
The people who ruined the internet (The Verge, 2023-11-01T13:00:00+00:00)
In the beginning, the internet was seen as an improvement on the spirit of the public library. Here was an opportunity to transcend the gatekeepers controlling
who could publish a book, allowing mankind to fully connect and share knowledge. Instead, we have ended up in a situation arguably worse than before, where
nearly all online information runs through a single company, which assumes a veneer of civic utility, of impassive authority, when it is very much not a neutral
entity.

“There were so many true believers at Google in the early days,” Cutts told me. “As companies get big, it gets harder to get things done. Inevitably, people
start to think about profit or quarterly numbers.” He claimed that, at least while he was there, search quality always came before financial goals, but he
believes that the public underestimates how Google is shaping what they see, saying, “I deeply, deeply, deeply believe search engines are newspaper-like
entities, making editorial decisions.”
</item 8>

<item 9>
The people who ruined the internet (The Verge, 2023-11-01T13:00:00+00:00)
she asked. “Or is this Google behaving differently than it used to?”

Sullivan had tried to convince me that Google was not behaving differently and, in fact, had not changed its search criteria in any major way for the past 20
years. Google wanted you to make good websites, and that was that. Everyone who tried to rank higher by messing with the algorithm would be blocked. Sullivan
even insisted that what these rule-breakers did should not be called SEO: he deemed it all “spam.” What is spam? “Spam is stuff that search engines don’t like.”

But the line between strategies that violate Google’s terms of service and strategies that don’t has always been blurry and inconsistently enforced. “I’ve never
seen this much tension in the industry in terms of, like, what Google says to do and what people are doing and getting away with,” Ray told me. “If you’re gonna
tell us that this stuff doesn’t work, make it stop working!”

Ray seemed like the most reasonable person I had spoken to so far.
</item 9>

<item 10>
5 things we learned so far about the Google antitrust case (TechCrunch, 2023-10-31T02:30:32+00:00)
The DOJ has said that Google gets 16 times more data than Bing does everyday.

The Google outcome could also have a ripple effect on other Big Tech cases. The FTC sued Amazon in September for using anticompetitive and unfair strategies to
illegally maintain its monopoly power. The DOJ has been investigating Apple for years over the company’s policy for third-party apps on its devices and whether
it unfairly favors its own products. There’s an ongoing case between the FTC and Facebook, wherein the agency calls on Facebook to sell Instagram and WhatsApp.

Enforcers will want to show that antitrust law is still relevant and can successfully take on the biggest, most powerful companies in the world.
</item 10>
=== END ITEM id=242162e880ffb5ef ===
