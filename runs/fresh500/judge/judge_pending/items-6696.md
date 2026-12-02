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

=== ITEM id=1f2be26fe80cb302 ===
Gold sentences and facts:
Sentence 0: 10:03 p.m.: Love hits Dillon out in the front, who makes his defender miss before racing beyond the marker for a first down.
  Fact 0.0: At 10:03 p.m., Love hits Dillon out in the front
  Fact 0.1: Dillon makes his defender miss
  Fact 0.2: Dillon races beyond the marker for a first down
Sentence 1: 9:24 p.m. — This time, Allen's aggressive decision works, as the Saints get the first down thanks to a 17-yard catch and run by Kamara.
  Fact 1.0: At 9:24 p.m., Allen's aggressive decision works
  Fact 1.1: The Saints get the first down thanks to a 17-yard catch and run by Kamara

Retrieved items:
<item 1>
Chiefs vs. Jets live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-10-01T23:47:00+00:00)
: FIELD GOAL. Harrison Butker knocks in another 37-yarder to keep the Chiefs in front with 2:15 remaining in the half. The Jets' pass rush put the pressure on
Patrick Mahomes on 3rd & 2 and came up with a huge stop in the red zone.

9:33 p.m.: Isiah Pacheco was pacing the Chiefs' drive, picking up 34 yards on the ground. Patrick Mahomes delivered a dime to WR Kadarius Toney on 3rd & 6 to
bring Kansas City into the red zone.

Chiefs 17, Jets 12

9:25 p.m.: TOUCHDOWN! Zach Wilson to TE CJ Uzomah for a one-yard pitch and catch on the goal line. Wilson found WR Randall Cobb for a clutch first down on 3rd &
5 to keep the Jets' TD hopes alive, then delivered a dime to Uzomah to capitalize on the Chiefs' turnover.
</item 1>

<item 2>
Chiefs vs. Packers live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-12-03T23:00:04+00:00)
What a moment!

10:53 p.m.: FIELD GOAL! Anders Carlson sinks his 40-yard attempt as Green Bay continues to set the pace. Chiefs still in striking distance, though.

Packers 24, Chiefs 19

10:52 p.m.: Mike Danna sends Love spiraling after frolicking into the pocket on third down. Just what the doctor ordered if you're Kansas City, who look poised
to force the Packers to bring their field goal team out.

10:50 p.m.: Malik Heath drops a defender after fielding a pass on a curl pattern. Green Bay has found a real rhythm in its latest drive.

10:46 p.m.: Another inch-perfect throw from Love to Doubs. Throwing off your back foot has never looked so clean.

Romeo Doubs got much more than the 16 yards needed for the first down
</item 2>

<item 3>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
That figure was 7.8 in Mahomes’ first year as the starter and has climbed every season since. It’s a testament to the Chiefs’ adaptability, but also a
reflection of plummeting explosive play rates.

Exec comment: “Yeah, it looks harder for them on offense until Mahomes finds (Travis) Kelce on every major third down, every major two-minute play, every major
touchdown. Kansas City has the luxury of their best players being their toughest players. Chris Jones is a very tough player. Kelce is a very tough player.
Mahomes is a very tough player. You wonder why they win the games? Because the games are won by the toughest teams most of the time.”

• Philadelphia Eagles: Has Jalen Hurts regressed? Where are the explosive pass plays?

What I think: Explosive passing is down through most of the league, including for the Eagles.
</item 3>

<item 4>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
A statement opening drive from Jacksonville ends in an Etienne TD @swaggy_t1#JAXvsNO on Prime Video

Also available on #NFLPlus https://t.co/89nUeCngbn pic.twitter.com/Y0k3aMHhha — NFL (@NFL) October 20, 2023

8:22 p.m. — The speedy Jamal Agnew takes a reverse and races down to the Saints two-yard line. The Jaguars are threatening early.

The flip to Jamal Agnew gets the @Jaguars down to the 2.#JAXvsNO on Prime Video

Also available on #NFLPlus https://t.co/89nUeCngbn pic.twitter.com/AeSr88NtkK — NFL (@NFL) October 20, 2023

8:21 p.m. — The Jaguars keep the drive alive, as Lawrence finds Christian Kirk for 10 yards, picking up the fourth first down of the drive.
</item 4>

<item 5>
Jets vs. Raiders live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-12T23:30:03+00:00)
If you tuned into "Sunday Night Football" expecting to see some offense, you tuned in on the wrong weekend.

The Jets and Raiders were locked into an old-school, defense-heavy primetime clash that featured nothing but six field goals through the first three quarters of
the game. It wasn't until 50 seconds into the fourth quarter that Las Vegas finally picked up the first touchdown, with Michael Mayer making a leaping grab in
the end zone to put the Raiders up 16-9.

In such a low-scoring game, that touchdown felt, even as early as it was, that it could be a game-winner. And indeed, it was as the Raiders held the Jets to
just a field goal the rest of the game and picked off Zach Wilson late to stymy New York in a 16-12 win.

MORE: What to know about Raiders 'SNF' hero Robert Spillane

It wasn't exactly a quarterback showdown that many might have expected in the preseason when this game appeared to be Aaron Rodgers vs.
</item 5>

<item 6>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
'Tis the season for horrors, and the Jaguars left New Orleans surviving a late scare against the Saints on "Thursday Night Football." '

Jacksonville improved to 5-2 on the season, as Doug Pederson's crew held off a late comeback attempt from New Orleans, emerging with a 31-24 victory. The win
pushes the Jaguars' winning streak to four games, while the loss dropped the Saints' record to 3-4.

The Jaguars controlled a majority of the game, getting out to an early lead in the first half and entering the fourth quarter up 24-9. At the time, the Saints
offense was completely out of sync, as quarterback Derek Carr had just thrown a pick-six to Foye Oluokun and was struggling to connect with any of his key
weapons, outside of running back Alvin Kamara.

However, Trevor Lawrence and the Jags let the Saints stick around, failing to put away the opposition.
</item 6>

<item 7>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
He dapped up trainers + QB Mike McCoy with smile headed back into locker room. pic.twitter.com/CDV5prPTeu — Cameron Wolfe (@CameronWolfe) October 19, 2023

6:26 p.m. — Doug Pederson said earlier on Thursday that he expects QB Trevor Lawrence to start tonight, pending a pregame workout. Lawrence is now going through
that regiment, so we'll see what the call is.

Trevor Lawrence doing dropbacks and throwing during pregame workout. Moving well. Jaguars HC Doug Pederson is watching from a distance without much worry.
pic.twitter.com/rsVQDKp4Af — Cameron Wolfe (@CameronWolfe) October 19, 2023

What time is Jaguars vs. Saints tonight?

Date : Thursday, Oct. 19

: Thursday, Oct. 19 Time: 8:15 p.m. ET (7:15 p.m.
</item 7>

<item 8>
Chiefs vs. Packers live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-12-03T23:00:04+00:00)
Romeo Doubs got much more than the 16 yards needed for the first down



📺: #KCvsGB on NBC

📱: Stream on #NFLPlus https://t.co/CQH1cx3gZS pic.twitter.com/BKmoRsoe7R — NFL (@NFL) December 4, 2023

10:43 p.m.: For the first time today, the ball is punted following a three-and-out. Green Bay defense held firm on that one. Love has a chance to add to the
Packers' lead.

10:39 p.m.: For the first time in ages, the Packers fail to conjure up any magic on offense. Chiefs finally get the ball. back with a chance to take the lead.

10:28 p.m.: TOUCHDOWN! Mahomes finds Noah Gray with a peel route to bring the Packers' lead back down to two. Your move, Mr. Love.

Noah Gray wide open in the end zone from 2 yards out
</item 8>

<item 9>
Prisco's Week 12 NFL picks: Jaguars beat Texans in AFC South battle, Saints get key divisional win vs. Falcons (CBSSports.com, 2023-11-23T21:30:38+00:00)
Jake Browning starts, but we have no real idea what he can do. The Steelers defense is good. We know that. The Steelers fired offensive coordinator Matt Canada
this week to hopefully liven up the offense. Kenny Pickett needs to play better now. He will here as the Steelers take it.

Pick: Steelers 23, Bengals 21

Sunday, 1 p.m. ET (CBS, Paramount+)

This is for first place in the division, with the Texans owning the Jaguars in recent years, winning 10 of 11 and blowing them out earlier this year. But the
Jaguars got back on track last week and Trevor Lawrence played well. That will continue here as the Jaguars take command of the division.

Pick: Jaguars 27, Texans 23

If you want a more analytical approach to your NFL picks, then I highly suggest that you check out the SportsLine Projection Model, which has been on fire this
year.
</item 9>

<item 10>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
8:55 p.m. — The Jaguars bring out a little razzle dazzle. Kirk takes a handoff, tosses it back to Lawrence and the QB finds Agnew for nine yards.

End of the first quarter: Jaguars 7, Saints 3

8:52 p.m. — Lawrence connects with Kirk for nine yards on third-and-three, and that's how the first quarter ends.

Jaguars 7, Saints 3

8:47 p.m. — Field goal! Grupe knocks down the 23-yard chip shot, and New Orleans is on the board with 1:26 left in the first quarter.

8:46 p.m. — Despite the excellent field position, the Saints cannot convert six yards out and instead have to settle for three points.

8:44 p.m. — A Kamara completion goes for seven yards, and the Saints have first-and-goal at the Jaguars six-yard line.

8:40 p.m. — Fumble!
</item 10>

<item 11>
Chiefs vs. Packers live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-12-03T23:00:04+00:00)
8:45 p.m.: Clyde Edwards-Helair keeps the chains moving after strutting through the trenches on third down. KC is into Green Bay territory.

8:42 p.m.: Patrick Mahomes leads the Chiefs out for their first possession. And it's gotten off to a good start thus far; two plays, two first downs for Kansas
City.

8:39 p.m.: TOUCHDOWN! Love hits Ben Sims for his first career touchdown! Great throw, great catch, and an even better drive. Doesn't get much slicker than that
to start the game.

First NFL TD for Ben Sims ✅

First Lambeau Leap for Ben Sims ✅
</item 11>

<item 12>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
Taysom Hill still showing he can do a little bit of everything. @T_Hill4#JAXvsNO on Prime Video

Also available on #NFLPlus https://t.co/89nUeCngbn pic.twitter.com/EA5c1wWtX7 — NFL (@NFL) October 20, 2023

10:01 p.m. — The Saints needed half a yard, Kamara gave them 17. The Saints running back sprints downfield for a major gain on fourth down.

10 p.m. — The Saints can't convert on third down, coming up a half a yard short. However, Allen is keeping the offense out to go for it on fourth down. New
Orleans is now one for nine tonight on third down.

9:58 p.m. — The second half is underway in New Orleans. The Saints get the ball to start the half, in desperate need of generating anything on offense.
</item 12>

<item 13>
Chiefs vs. Packers live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-12-03T23:00:04+00:00)
Yikes...

Packers 14. Chiefs 6

9:00 p.m.: TOUCHDOWN! Green Bay's second drive of the game ends much like the first, with Love firing an arrow to Watson to add to Green Bay's early advantage.

Packers 14, Chiefs 3

End of first quarter: Packers 7, Chiefs 3

8:50 p.m.: FIELD GOAL! Harrison Butler sinks his field goal after a pair of sacks relegate Kansas City to bringing its special teams onto the field.

Packers 7, Chiefs 3

8:48 p.m.: Isiah Pacheco gallops on the outside to grab a heap of yardage. Kansas City is on the brink of a score.

8:47 p.m.: Great composure by Mahomes and Marquez Valdez-Scantling, both of whom combine to keep Kansas City in the ascendancy.

8:45 p.m.
</item 13>

<item 14>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
After looking dead in the water, the Saints have come alive.

10:56 p.m. — Carr connects with Thomas on the first play of the drive for a gain of 17. He follows that up by finding Hill at the 18-yard line for the 19-yard
reception.

10:54 p.m. — Turnover on downs! Lawrence gives it to Etienne Jr. on a read option, but the Saints wrap up by the running back before he can get the first down.
Stop me if you've heard me say this — the Saints' defense is the sole reason this is remains a close game. This time, the unit sets up Carr and the offense at
their own 47-yard line with 7:29 left.
</item 14>

<item 15>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
However, the NFL does not just want to stop at $18 billion. It wants to become a $27 billion league in 4 years. But it must address a few skeletons in its
closet before reaching that goal.

If you were around in the 1970s (that would make you at least 50 years old today), you would know that the NBA did not have the mass appeal that it enjoys now.
With average game attendance hovering around 8,000 a game, it was one of the darkest periods of the basketball league. Drug abuse, brawls on the hardwood court
that sometimes spilled over onto coaches and players – it wasn’t a pretty sight. As reported in the Washington Post, even though there are no reliable figures
on cocaine use by players, “estimates by people in the game range from 40 percent to 75 percent.”
</item 15>

<item 16>
Chiefs vs. Packers live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-12-03T23:00:04+00:00)
He's unable to find the target again on the two-point conversion, however, keeping the Packers in control (just barely).

Packers 14, Chiefs 12

9:54 p.m.: Mahomes does it again! Delicate touch pass between the Magic Man and Kelce results in yet another first down on third-and-long. Kelce's up to 81
yards on four grabs. Kansas City is threatening to breach into the red zone.

9:47 p.m.: Mahomes hits Kelce with a floated effort as the Chiefs open the first half with a flourish. Need more of that going forward.

End of second quarter: Packers 14, Chiefs 6

9:10 p.m.: FIELD GOAL! Kansas City's explosive offense has been held in check thus far. Despite showing flashes of what they can accomplish, the Chiefs were
held to another field goal in this one. Yikes...

Packers 14. Chiefs 6

9:00 p.m.
</item 16>

<item 17>
Prisco's Week 12 NFL picks: Jaguars beat Texans in AFC South battle, Saints get key divisional win vs. Falcons (CBSSports.com, 2023-11-23T21:30:38+00:00)
Thursday, 12:30 p.m. ET (Fox, fubo)

This is a big game in the division for both teams, a survival test for Green Bay and a big one for the Lions if they want to try and get home-field advantage in
the conference. The Lions have had defensive issues as of late and Jordan Love has played well the past two weeks. That will keep the Packers in this game, but
the Lions win it.

Pick: Lions 31, Packers 27 (Result: Packers 29, Lions 22)

Thursday, 4:30 p.m. ET (CBS, Paramount+)

The Commanders are coming off a dud last week against the Giants, while Dallas is flying high. The Cowboys are playing as well as any team in the league.
Washington's offensive line is an issue, which will lead to the Cowboys having a field day with their defensive front. Dak Prescott plays well again. Cowboys
roll.
</item 17>

<item 18>
Chiefs vs. Packers live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-12-03T23:00:04+00:00)
📺: NBC & Peacock pic.twitter.com/baSjmT7IR5 — Sunday Night Football on NBC (@SNFonNBC) December 4, 2023

7:40 p.m.: The Chiefs are rocking their all-white kits. Perfect for a winter wonderland like Lambeau Field, don't you think?

7:35 p.m.: Taylor's fans are in euphoria at the sight of her at tonight's game. Can you blame them?

The Swifties were ready for Taylor Swift's arrival! pic.twitter.com/6L0XDhikIl — Sunday Night Football on NBC (@SNFonNBC) December 4, 2023

7:20 p.m.: Taylor Swift is in attendance for tonight's game. Hopefully, she'll be greeted with an enthralling affair.

Taylor Swift and Brittany Mahomes are cheering on the Chiefs in Green Bay! #ChiefsKingdom
</item 18>

<item 19>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
As he scrambled to his right on third down, he appeared to reach for his groin after throwing the incomplete pass. He stayed down for a bit, spoke to the
training staff, and eventually walked his way to the sidelines.

11:03 p.m. — The Jaguars pick up a first down, but are stopped on three straight plays and will have to punt. I mentioned this earlier, Jacksonville let New
Orleans hang around and now are paying for it. The Saints have the ball with 4:30 to go.

Jaguars 24, Saints 24

10:57 p.m. — Touchdown! Bang-bang-TD. Carr tosses one for Thomas at the back of the end zone, and the receiver is able to stay inbounds for the score. New
Orleans wasted no time at all getting down field and in the end zone. The Saints go for two, and Carr lofts one to a wide open Kamara to tie the game.
</item 19>

<item 20>
Chiefs vs. Jets live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-10-01T23:47:00+00:00)
10:55 p.m.: FUMBLE! Zach Wilson tried to drop back before he had full control of the snap and he fumbled. Chiefs DT Tershawn Wharton was quick to react, jumping
on the ball to gain possession for Kansas City. The Chiefs will take over from NYJ 47 with 7:24 remaining in the game.

Chiefs 23, Jets 20

10:48 p.m.: FIELD GOAL. Harrison Butker hits a 26-yard chip shot to put the Chiefs back in front. The Jets' defense held strong on 3rd & 9 inside their own 15
yard line to put an end to a 14-play, 80-yard drive by Kansas City. There is 10:51 to play in the game.

10:45 p.m.: The Chiefs are in the red zone. Patrick Mahomes has completed seven passes on this drive alone to march Kansas City into New York territory.
</item 20>

<item 21>
Chiefs vs. Jets live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-10-01T23:47:00+00:00)
Mike Tirico (play-by-play) and Cris Collinsworth (color analyst) will be on the call from MetLife Stadium while Melissa Stark will serve as the sideline
reporter. The crew is entering their second season together after Tirico replaced play-by-play legend Al Michaels while Stark took over for Michele Tafoya.

Fans can also stream the game via Peacock or NBCSports.com with a subscription, along with Fubo, which offers a free trial.

Viewers in Canada can stream every NFL game via DAZN.

Chiefs vs. Jets start time

Date: Sunday, Oct. 1

Sunday, Oct. 1 Start time: 8:20 p.m. ET (7:20 p.m. CT)

The Chiefs vs. Jets game will kick off at 8:20 p.m. ET, which is the same time that all "Sunday Night Football" games for the 2023 NFL season are set to begin.
</item 21>

<item 22>
Lions vs. Packers live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-09-28T23:54:07+00:00)
The rookie tight end has been producing at a historic clip so far. And it looks like he's on pace for another standout showing this week.

8:26 p.m.: Jahmyr Gibbs and David Montgomery look a formidable duo in the backfield. Just collaborated to push the Lions forward as they move the chains for the
first time today.

8:21 p.m.: FIELD GOAL! Packers open the scoring courtesy of an Anders Carlson field goal. Lions defense held tough, all things considered. Aidan Hutchinson
burst through the trenches to send Love tumbling to precipitate the stop.

Packers 3, Lions 0

8:14 p.m.: INTERCEPTION! Rudy Ford swipes Jared Goff's errant pass from the sky and takes it back 16 yards to put the Packers on the cusp of the end zone!
That's Goff's third interception in as many games!

8:13 p.m.: Lions starting the game with the ball.
</item 22>

<item 23>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
A MASSIVE stop for the Saints defense on 4th and inches 😱#JAXvsNO on Prime Video

Also available on #NFLPlus https://t.co/89nUeCngbn pic.twitter.com/hkRxyrs29q — NFL (@NFL) October 20, 2023

10:53 p.m. — Etienne Jr. gets three straight runs, but on third down, he is tackled inches short of a first down. Pederson is electing to keep the offense out
there.

10:50 p.m. — The Saints can't catch a break. The defense stops the Jaguars on third down, but Paulson Adebo is called for pass interference, giving Jacksonville
the automatic first down. The pass looked high, so Adebo felt it was uncatchable, but the officials disagree.

10:47 p.m. — After a promising last drive, Carr and Co. get nothing generated and the drive ends in a three-and-out.
</item 23>

<item 24>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
The Saints have been held without a touchdown through the first three quarters, but are knocking on the door with third-and-one.

10:32 p.m. — Rayshawn Jenkins take a bad penalty in the end zone for the Jaguars, hitting Foster Moreau late on an incomplete pass. The Saints move up to just
two yards out.

10:31 p.m. — Taysom Hill gets the call on back-to-back plays for the Saints. Taking it himself each time, he picks up gains of one and five to move the chains.

10:26 p.m. — Allen continues to be aggressive on fourth down. After a Kamara catch comes up two yards short, he takes a handoff on fourth down and moves the
chains. New Orleans has the ball at the Jaguars' nine-yard line with just over two minutes to go in the quarter.

10:25 p.m.
</item 24>

<item 25>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
Jacksonville is down to the New Orleans 16.

8:17 p.m. — A 21-yard completion to Evan Engram is followed by a dump off to Travis Etienne Jr., who races for a gain of 15 yards to get the Jaguars into Saints
territory.

8:15 p.m. — The kickoff is away in New Orleans, and Week 7 is underway. Trevor Lawrence and the Jaguars start with the ball.

Pregame

7:56 p.m. — With Jamaal Williams returning tonight for New Orleans, it marks the first time this season that both Williams and Alvin Kamara are in the Saints
backfield. Kamara missed the first three games of the season due to a suspension.

7:43 p.m. — The Jaguars enter Week 7 with a perfect 2-0 record as the away team. However, the Saints are 1-1 this season at home at the Caesars SuperDome.

7:19 p.m.
</item 25>

<item 26>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
We’ve seen the Buffalo Bills incur devastating injuries. Here we’ll address 10 teams with the shortest Super Bowl odds, running through what I think and what
NFL insiders have to say.

The full Pick Six menu this week:

• Unanswered questions for contenders

• When “playing to win” goes too far

• Championship roster, rookie kicker

• Do they make wristbands for coaches?

• Giants, Vikings and winning too soon

• Two-minute drill: Wackiest win in a while

GO DEEPER The Eagles' 'tush push' play is taking over the NFL. But is it working?

1. Where do the top 10 current Super Bowl contenders stand one-third of the way through the season? Let’s hit key questions facing the Chiefs, Eagles, 49ers,
Bills, Bengals, Cowboys, Ravens, Lions, Dolphins and Jaguars.

You can scroll through the latest Super Bowl future odds from BetMGM below.

• San Francisco 49ers: What do they have in Purdy?
</item 26>

<item 27>
Chiefs vs. Packers live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-12-03T23:00:04+00:00)
For 59 minutes, the story of Week 13's 'Sunday Night Football' clash was Jordan Love. The first-year starter continued to showcase his evolution as a big-game
player, dicing up Kansas City's All-World defense with incredible efficiency.

Then came the blown calls.

The Packers edged past the Chiefs on Sunday, beneficiaries of another Love masterpiece — an increasingly common sight in the 2023 season. But it was the game's
final moments that drew the most intrigue, mostly because of their incredulous nature.

Jonathan Owens was whistled for an unnecessary roughness that never was on the game's final drive, penalized for crashing into a scrambling Patrick Mahomes on
the field of play. Soon after, Marquez Valdes-Scantling was seemingly impeded by Green Bay cornerback Carrington Valentine on a streak play, an unabashed pass
interference call in most circumstances. The umpires fell silent.
</item 27>

<item 28>
Chiefs vs. Jets live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-10-01T23:47:00+00:00)
Jets LB CJ Mosley picks off Patrick Mahomes on the first play of the drive. He was looking at TE Travis Kelce on a 35-yard pass but Mosley read it perfectly and
Mahomes underthrew his target. The Jets take over from their own 35 with two timeouts and 18 seconds on the clock.

9:46 p.m.: MISSED FIELD GOAL. Greg Zuerlein's 52-yard attempt hits off the upright to bring a disappointing end to the Jets' drive. Patrick Mahomes and the
Chiefs will have 26 seconds and two timeouts from their own 34 to try and make something happen before the end of the half.

9:43 p.m.: Zach Wilson is marching the troops! The Jets QB is putting together an impressive two-minute drill. He has led an eight-play, 41-yard drive to bring
the Jets to Kansas City's 34 yard line.

Chiefs 20, Jets 12

9:36 p.m.: FIELD GOAL.
</item 28>

<item 29>
Chiefs vs. Jets live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-10-01T23:47:00+00:00)
11:13 p.m.: We have hit the two-minute warning. The Jets burned all of their timeouts and the Chiefs have the ball on the NYJ 11 facing a 3rd & 8. New York's
comeback hopes hinge on this next play.

11:06 p.m.: The Jets intercepted Patrick Mahomes on 3rd & 20 but a controversial defensive holding call gives the ball back to the Chiefs with an automatic
first down. Jets head coach Robert Saleh is letting the officiating crew hear it after that crucial call. There is 4:29 remaining in the game.

11:02 p.m.: What a play from Patrick Mahomes! The Chiefs faced a 3rd & 22 and Mahomes saw an opening to run up the middle, taking off for a 24-yard gain to pick
up a massive first down.

10:55 p.m.: FUMBLE!
</item 29>

<item 30>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
He is regulated to pass from the pocket, but you are taking away the biggest weapon the offense had when you do that. Odell (Beckham) is not that guy anymore.
Who are you truly afraid of on that offense? Nobody but Lamar, and if you are not using Lamar in a certain capacity, he becomes just like the rest of these
quarterbacks around the league — hit or miss.”

• Jacksonville Jaguars: Are they ready for prime time?

What I think: Trevor Lawrence’s knee injury was the big concern coming out of Sunday. If he’s out, expectations shift dramatically. More than the other AFC
contenders, the Jaguars seem early in their life cycle, still finding their way. That makes them a little harder to trust in big spots but also leaves greater
space for growth. Let’s hope those test results on Lawrence’s knee come back clear.

Exec comment: “I like Jacksonville. Doug (Pederson) has a championship pedigree. This team is relatively young. They are scrappy.
</item 30>

<item 31>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
The October 1 matchup between the Chiefs and the Jets drew 27 million viewers. And became the most-watched Sunday TV show since the last Super Bowl! And the
last Super Bowl had an actual concert by Rihanna.

Revealed: The Dark Side Of Pat McAfee & Why Rob Gronkowski Is In The Firing Line

Kaepernick, who? Deflategate, what? In the media frenzy surrounding the two lovebirds, other issues get thrown out of the window. How can fans forget that the
NFL is also organizing games outside the American borders with a view to garnering international appeal? The NFL has scheduled 5 games abroad this season. It is
also addressing the concussion controversies. It recently added both new concussion rules and a new $100 million initiative called “Play Smart, Play Safe,” to
make the sport safer for players. And all the effort is showing.
</item 31>

<item 32>
Chiefs vs. Jets live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-10-01T23:47:00+00:00)
Kansas City takes over from its own 12 yard line with 7:28 to play in the third.

10:19 p.m.: The Jets have all the momentum now. The Chiefs go three-and-out after Patrick Mahomes failed to connect with WR Marques Valdes-Scantling on a deep
pass on 3rd & 16. New York will take over from its own 47 yard line after an 11-yard punt return from Xavier Gipson.

Chiefs 20, Jets 20

10:14 p.m.: TWO-POINT CONVERSION. Zach Wilson scrambled and dove into the end zone to complete the attempt. We have a tied ball game.

10:13 p.m.: TOUCHDOWN! Zach Wilson to Allen Lazard on a 10-yard pass. The Jets QB is catching fire, leading a seven-play, 75-yard drive to open up the second
half.

10:09 p.m.: Zach Wilson has the Jets' offense moving!
</item 32>

<item 33>
Chiefs vs. Packers live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-12-03T23:00:04+00:00)
(Via: @Chiefs)



📺: NBC & Peacock pic.twitter.com/baSjmT7IR5 — Sunday Night Football on NBC (@SNFonNBC) December 4, 2023

Travis Kelce takes the field for another prime time game with Taylor Swift.

(Via: @Chiefs)
</item 33>

<item 34>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
Saints on Week 7 "Thursday Night Football."

Jaguars vs. Saints score

1 2 3 4 F Jaguars 7 10 7 7 31 Saints 3 3 3 15 24

Jaguars vs. Saints live results, highlights from 'Thursday Night Football'

(All times Eastern)

Final: Jaguars 31, Saints 24

11:25 p.m. — Three QB kneels from Lawrence, and the Jaguars leave New Orleans with a win. Ultimately the offense for the Saints could not put things together
until it was too little, too late. Jacksonville improves to 5-2, while New Orleans drops to 3-4.

11:23 p.m. — Carr targets Olave on the outside, but Buster Brown locks up the Saints wide receiver and it falls incomplete. That's going to do it, as the Saints
come close to making an incredible comeback, but fall just short.

11:21 p.m.
</item 34>

<item 35>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
The Jets would have taken possession with barely more than a minute remaining, no timeouts and Zach Wilson behind center facing a ferocious Eagles pass rush.
Was having Hurts pass in a situation when gaining a first down is unlikely the smart play under the circumstances?

“Are coaches not willing to go against the slight statistical benefit that WPA (win probability added) provides?” the exec asked. “Is it no longer OK to let
your defense win the game when it clearly has a huge talent/performance advantage? This Eagles game was 14-12, not 37-35.”

Critics attuned to the trend toward aggressiveness pounce when teams pass up chances to go for the kill. Coaches know team owners tend to be fans, not football
strategists. They know owners listen to these criticisms. That can provide an incentive to make the aggressive play, to go down swinging.

“Everybody thinks they are playing Brady, Manning or Rodgers in two-minute,” a veteran coach said.
</item 35>

<item 36>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
8:28 p.m. — The Saints narrowly avoid a three-and-out on their opening drive, as Derek Carr finds Alvin Kamara for a gain of five yards on third-and-4.

Jaguars 7, Saints 0

8:23 p.m. — Touchdown! Etienne Jr. barrels in from two yards out, and just like that, the Jaguars are on the board. Lawrence and Co. made it look easy against a
Saints defense who had not given up an opening drive TD since last season. Brandon McManus' extra point is good, and it's a seven-point lead just 5:16 into the
game for Jacksonville.
</item 36>

<item 37>
Prisco's Week 12 NFL picks: Jaguars beat Texans in AFC South battle, Saints get key divisional win vs. Falcons (CBSSports.com, 2023-11-23T21:30:38+00:00)
The Raiders have looked so much better the past three games, but this is a tough test against a wounded Super Bowl champ. The Chiefs get back on track here.

Pick: Chiefs 27, Raiders 17

Sunday, 4:25 p.m. ET (CBS, Paramount+)

The Eagles are playing on a short week after a road victory over the Chiefs on Monday night. The Bills are coming off an impressive victory over the Jets. Josh
Allen looked good in that game, and he will in this one. He keeps it close, but the Eagles find a way late.

Pick: Eagles 31, Bills 30

Sunday, 8:20 p.m. ET (NBC, fubo)

The Chargers are having major issues right now and face one of the best teams in the league in this one. The Ravens offense will miss tight end Mark Andrews,
but the Chargers defense is perfect for any team throwing the football.
</item 37>

<item 38>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
6:52 p.m. — On the topic of injuries, Saints running back Jamaal Williams has been activated off injured reserves and is expected to play against the Jaguars.
He has not played since Week 2 after suffering a hamstring injury.

Saints activated RB Jamaal Williams off injured reserve and he is expected to play tonight vs. the Jaguars. — Adam Schefter (@AdamSchefter) October 19, 2023

6:36 p.m. — No more need to speculate on Lawrence. The Jaguars QB is set to start against the Saints.

Jaguars HC Doug Pederson told me Trevor Lawrence will start tonight.



Lawrence just finished his 20-minute pregame workout where he showed good lateral movement making cuts and throwing on the run. He dapped up trainers + QB Mike
McCoy with smile headed back into locker room.
</item 38>

<item 39>
Jets vs. Raiders live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-12T23:30:03+00:00)
10:26 p.m.: For the second time today, O'Connell takes a bad sack out to the Jets 42 that takes the Raiders out of field-goal range, but Jacobs catches a short
pass and runs it up — ruled a carry since it was a lateral — for 12 yards to bring up a much more manageable third-and-6.

10:25 p.m.: Following a rush of no gain by Jacobs, Meyers makes a catch in front of a few defenders and makes them miss to pick up eight yards. O'Connell then
goes with a pop pass to Jacobs, who bursts to the right sideline for three yards and the first down to the Jets 34.

10:19 p.m.: Quick three-and-out by the Jets, as Wilson steps up and fires an incompletion and Hall is brought down for a loss of a yard by Butler.
</item 39>

<item 40>
Lions vs. Packers live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-09-28T23:54:07+00:00)
NFL WEEK 4 PICKS: Straight up | Against the spread | Projection model

The Sporting News tracked live updates from Thursday's clash between the Lions and the Packers. Scroll below to check out highlights and live results as two of
the NFC's oldest sides faced off for NFC North glory.

Lions vs. Packers score

1 2 3 4 F Lions 14 13 0 7 34 Packers 3 0 8 9 20

Lions vs. Packers live updates, highlights from Thursday Night Football

(All times Eastern)

End of fourth quarter: Lions 34, Packers 20

11:19 p.m.: Lions complete yet another fourth down, officially putting the game on ice.

11:12 p.m.: Onside kick spills out of bounds, and it's looking like that might be that. Packers have one timeout remaining but Montgomery's fiery run through
the tackles should make that obsolete.

11:11 p.m.: FIELD GOAL!
</item 40>

<item 41>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
Grupe doinks the extra point off the uprights and in to make it 24-16 with 14:21 left.

With DT Khalen Saunders lead blocking, Taysom Hill walks into the end zone 🙌#JAXvsNO on Prime Video

Also available on #NFLPlus https://t.co/89nUeCngbn pic.twitter.com/dsN6wkMGKb — NFL (@NFL) October 20, 2023

10:37 p.m. — The Saints toss it to Kamara, but he's chased down by the Evan Lloyd before getting over the end zone. New Orleans has to go for it on fourth down
from a yard out.

End of the third quarter: Jaguars 24, Saints 9

10:33 p.m. — Kamara is denied twice from two yards out, and that's how the third quarter ends.
</item 41>

<item 42>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
19 Time: 8:15 p.m. ET (7:15 p.m. CT)

The Week 7 edition of "Thursday Night Football," featuring the Saints and Jaguars, is set to begin at 8:15 p.m. ET. That will be the normal start time for all
of Amazon's "TNF" games in 2023.

The game is taking place in New Orleans, which is located in the Central time zone. So, those in that market will be able to catch the came at 7:15 p.m. local
time.

What channel is Thursday Night Football on tonight?

TV channel (Jacksonville) : WJAX (Channel 47)

: WJAX (Channel 47) TV channel (New Orleans) : WDSU (Channel 6)

: WDSU (Channel 6) Live stream: Amazon Prime Video | DAZN (in Canada)

Amazon Prime serves as the home of "Thursday Night Football" and will be for the next decade.
</item 42>

<item 43>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
With it being fourth down, McManus comes out for a field goal.

9:38 p.m. — Interception! Marcus Lattimore comes up with a massive play for the Saints, picking off Lawrence down inside the 10-yard line with just 34 seconds
to go in the half. Lawrence was looking for Agnew, but Lattimore dove in front of the receiver for the pick. The officials are going to review to see if
Lattimore maintained possession, otherwise it may be an incomplete pass.

9:36 p.m. — Fake punt! Not so fast! Pederson dips into bag of tricks and calls for the fake punt. Logan Cooke connects with Tim Jones for a 17-yard gain, and
the Jaguars keep possession. That took some stones on Pederson's part, but it pays off, giving Lawrence and the offense a chance to find the end zone before the
end of the half.

9:35 p.m.
</item 43>

<item 44>
Lions vs. Packers live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-09-28T23:54:07+00:00)
Lions are closed to adding a second score.

8:40 p.m.: Since the interception, it's felt as if Goff and the Lions can get anything they want. Gibbs is lightning in a bottle, while Montgomery brings the
thunder. This drive just continues to get lengthier and lengthier.

8:34 p.m.: Lions are looking menacing as can be in the trenches. Isaiah Buggs sends Love spiraling with a crunching hit behind the line. The Packers are giving
the ball back to the Lions on a three-and-out.

8:29 p.m.: TOUCHDOWN! Amon-Ra St. Brown leaps, stretches and reels in Goff's feather towards the corner of the end zone! Detroit showing just what its offense
can do when its clicking.

Lions 7, Packers 3

8:27 p.m.: Sam LaPorta gets beyond his marker with a strong move and plods 35 yards down the field.
</item 44>

<item 45>
Chiefs vs. Jets live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-10-01T23:47:00+00:00)
Chiefs 17, Jets 2

9:09 p.m.: SAFETY! The Jets get on the board by way of a face mask penalty on Chiefs RT Jawaan Taylor in the end zone.

9:05 p.m.: Zach Wilson connected with Ty Conklin for an 11-yard gain, but the Jets TE was still five yards short of the first down marker. New York was forced
to punt the ball back to Kansas City, pinning the Chiefs inside their own 10.

End of first quarter: Chiefs 17, Jets 0

9:02 p.m.: Zach Wilson found Garrett Wilson on a 10-yard pass to pick up a first down on 3rd & 7 and keep the Jets' drive alive. After a 10-yard sack and a
short four-yard gain, New York will face a 3rd & 16 from its own 43 yard line to begin the second quarter.

Chiefs 17, Jets 0

8:54 p.m.
</item 45>

<item 46>
Lions vs. Packers live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-09-28T23:54:07+00:00)
9:15 p.m.: FIELD GOAL! The good times keep on rolling for Detroit, which adds to its lead after another standout drive spearheaded by Goff and Montgomery. The
Lions are rolling early.

Lions 17, Packers 3

End of first quarter: Lions 14, Pacers 3

8:51 p.m.: Impressive play-calling for the Lions, who continue to carve their way up the field.

8:50 p.m.: Love has been unable to find a rhythm in his first few possessions. Another gives Detroit another chance to make the Lions' life a living hell.

8:43 p.m.: TOUCHDOWN! Montgomery goes into his right tackle before finding the end zone. Detroit's office os cooking with gan.

Lions 14, Packers 3

8:42 p.m.: Decent scamper by Goff brings Detroit right to the cusp of pay first. Lions are closed to adding a second score.
</item 46>

<item 47>
Chiefs vs. Packers live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-12-03T23:00:04+00:00)
Good for a 20-yard gain. Green Bay trots into Kansas City territory.

8:23 p.m.: The ball tumbles into the end zone and away we go! Love and the Packers spill onto the field to lead off tonight's matchup in the cold.

8:22 p.m.: Jordan Love's first career start came against the Chiefs in 2021. He'll be hoping for a better showing this time around. Given the level that he's
been playing at in recent weeks, he has a good chance of doing so.

8:00 p.m.: Will Kelce put on a showcase in front of her beau? The world will find out soon enough...

Travis Kelce takes the field for another prime time game with Taylor Swift.

(Via: @Chiefs)
</item 47>

<item 48>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
9:15 p.m. — Olave is the target again on third down, but Carr's pass attempt is broken up by Tre Herndon. The Saints have to punt the ball away as the second
quarter reaches the halfway point, with 7:17 left in the half.

9:12 p.m. — On the first offensive play of the drive, Carr dumps it off to Kamara, who runs for a gain of 21 yards.

9:10 p.m. — The New Orleans defense comes up with a big stop, forcing the Jaguars to a three-and-out. The Saints get the ball back unscathed after failing on
the fourth down attempt.

9:05 p.m. — The Saints cannot convert on fourth down, as Carr's pass attempt to Chris Olave is tipped away from the receiver. The Jaguars get the bal at their
own 44.

9:05 p.m.
</item 48>

<item 49>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
It led to two fourth quarter touchdowns by New Orleans that tied the game with less than six minutes to go, and the momentum had fully shifted at Caesers
SuperDome to the home side.

That was until Christian Kirk came through for the Jaguars. After the two sides exchanged punts, the wide receiver broke loose for a 44-yard touchdown,
re-taking the lead for Jacksonville with 3:08 left to go.

The Saints nearly tied the game up in the final seconds of the game. Tight end Foster Moreau had a touchdown in his fingertips on third-and-goal, but he could
not come up with the catch. A pass to Chris Olave on fourth down was broken up, as the Jags held on for the win.

POWER RANKINGS: Where Saints, Jaguars check in among NFL's best teams entering Week 7

The Sporting News provided updates and highlights from Jaguars vs. Saints on Week 7 "Thursday Night Football."

Jaguars vs.
</item 49>

<item 50>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
8:40 p.m. — Fumble! Tevaughn Campbell runs into Agnew on the punt, forcing the Jaguars returner to muff the ball and the Saints recover yet again. Back-to-back
breaks for New Orleans, who takes over possession deep into Jacksonville territory with 3:36 left in the first quarter.

Jamal Agnew was ready to receive the punt but his own teammate came in and just completely took him out.



Some messy football.pic.twitter.com/UxavIZXbZf — Ari Meirov (@MySportsUpdate) October 20, 2023

8:40 p.m. — The Saints can't take advantage of the fumble, as the Jaguars force a three-and-out.

8:37 p.m. — Fumble! On the Jaguars first offensive play after the missed Saints field goal, Kirk loses control of the ball after securing a catch and the Saints
come up with the recovery. It was Paulson Adebo that punched the ball out.
</item 50>

<item 51>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
And all the effort is showing.

According to Joe Pompliano, “The NFL will bring in $20 billion in revenue this year, more than the Premier League, La Liga, Bundesliga, Serie A, and Ligue 1
combined.” Coming to the strategy part, a curious mind would perhaps think can they take a leaf out of the NBA’s playbook and reinvigorate its appeal as it aims
to conquer international audiences?

Can the NFL take a leaf out of the NBA’s grisly past and glorious recovery?

The NFL is already the world’s richest league. Calling it an incredible feat would be a gross understatement. Consider this: the English Premier League, which
is broadcast in over 212 territories, has a revenue of just $6 billion, while football games are primarily viewed in America only. However, the NFL does not
just want to stop at $18 billion.
</item 51>

<item 52>
Chiefs vs. Packers live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-12-03T23:00:04+00:00)
📺: #KCvsGB on NBC

📱: Stream on #NFLPlus https://t.co/CQH1cx3gZS pic.twitter.com/SFNXGRVAga — NFL (@NFL) December 4, 2023

Packers 21, Chiefs 19

End of third quarter: Packers 21, Chiefs 12

10:23 p.m.: Pacheco is as hard-nosed as they come. Just carried an entire pile on his back to take the ball to the goal line. What a showing by the second-year
ball-carrier, who is up over the century mark today.

Isiah Pacheco with a little help from his friends 😮



📺: #KCvsGB on NBC

📱: Stream on #NFLPlus https://t.co/CQH1cx3gZS pic.twitter.com/nAohFvTg0S — NFL (@NFL) December 4, 2023

10:11 p.m.
</item 52>

<item 53>
Chiefs vs. Jets live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-10-01T23:47:00+00:00)
Chiefs 17, Jets 0

8:54 p.m.: TOUCHDOWN! Patrick Mahomes finds TE Noah Gray wide open for a 34-yard TD to give the Chiefs a 17-0 lead. With too much attention on star TE Travis
Kelce, Gray was able to escape free for his first touchdown of the season.

8:47 p.m.: Jets RB Breece Hall ran for an 11-yard first down on the first play of the drive, but that was all New York's offense could put together. Zach
Wilson's throw to TE Ty Conklin fell incomplete on 3rd & 1, forcing the Jets to punt again. The Chiefs will take over at their own 11 yard line with 6:12 to
play in the first quarter.

Chiefs 10, Jets 0

8:40 p.m.: TOUCHDOWN! Isiah Pacheco hardly even gets touched on a 48-yard carry for the first touchdown of the game.
</item 53>

<item 54>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
The Saints get the ball to start the half, in desperate need of generating anything on offense.

End of first half: Jaguars 17, Saints 6

9:44 p.m. — Carr fumbles the ball, it's recovered by one of his lineman, and that's how the first half ends. A fitting end for the Saints, who could get nothing
going on offense, leaving the field to boos from the New Orleans fans.

Jaguars 17, Saints 6

9:42 p.m. — Field goal! McManus sinks his first attempt of the night, extending the Jaguars lead to 11 with just 32 seconds left in the half. Pederson's
aggression pays off, as the fake punt leads to three points.

9:41 p.m. — Call reversed! After review, the officials deem the ball hit the ground as Lattimore was trying to make the completion, ruling the play an
incomplete pass rather than an interception.
</item 54>

<item 55>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
Randy Mueller raised the thought last week, recalling examples from his career as a GM when offering a pick one round higher than a prospect’s actual draft
round proved alluring. Detroit used a third-round choice for Hooker, who is recovering from ACL surgery. Hooker would have been valued higher if healthy. Could
that be true again at some point in the future?

• News that Indianapolis Colts rookie quarterback Anthony Richardson might undergo season-ending shoulder surgery could carry a silver lining. Richardson got to
play enough for the Colts to evaluate where he stands, but if he shuts it down for the season, neither he nor the team would have to suffer through a full
season of growing pains. Gardner Minshew’s three-pick game against Jacksonville on Sunday works against the idea Indy is better positioned to compete with the
journeyman in the lineup, but most coaches and execs I’ve spoken with believe that to be the case in the short term.
</item 55>

<item 56>
Chiefs vs. Jets live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-10-01T23:47:00+00:00)
Instead, the Chiefs offense was powered by RB Isiah Pacheco who rushed for 115 yards and a touchdown.

If you missed any action from a back-and-forth "Sunday Night Football" game, The Sporting News had you covered with live updates, highlights and more.

Chiefs vs. Jets final score

1 2 3 4 F Chiefs 17 3 0 3 23 Jets 0 12 8 0 20

Chiefs vs. Jets results, highlights from 'Sunday Night Football'

All times are Eastern.

Final: Chiefs 23, Jets 20

11:16 p.m.: Patrick Mahomes with a heads-up play. The star QB scrambled for a first down and could have trotted into the end zone untouched, but elected to
slide at the one-yard line and put a bow on this game. The Chiefs are going to come away with a tightly contested victory.

11:13 p.m.: We have hit the two-minute warning.
</item 56>

<item 57>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
It's clear that Carr and his receivers aren't quite on the same page. As the two-minute warning hits, it will be fourth-and-five for the Saints.

9:24 p.m. — This time, Allen's aggressive decision works, as the Saints get the first down thanks to a 17-yard catch and run by Kamara.

9:23 p.m. — The boos are raining down at the SuperDome, as it's another failed third down for the Saints. However, they are going to go for it on
fourth-and-three.

9:20 p.m. — The Saints defense comes through again for Dennis Allen and Co., forcing the second-straight, three-and-out for the Jaguars. A bad penalty by
Antonio Johnson on the punt gives the Saints extra yards, as he runs into returner Rashid Shaheed. It's a 15-yard penalty, and New Orleans starts at the
Jacksonville 46-yard line.

9:15 p.m.
</item 57>

<item 58>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
Foye Oluokun makes a house call off the deflection ‼️ #JAXvsNO on Prime Video

Also available on #NFLPlus https://t.co/89nUeCngbn pic.twitter.com/6dwZB25nxD — NFL (@NFL) October 20, 2023

10:12 p.m. — An interesting play call for the Jaguars on third down just now. Needing six yards at their own 29, the call from the sidelines is a draw, and
Etienne Jr. comes up less than a yard short of a first down. Pederson elects not to go for it, and the Jaguars will punt away. Jacksonville is playing a
dangerous game, letting New Orleans stick around.

Jaguars 17, Saints 9

10:06 p.m. — Field goal! Grupes improves to three of four on the night, booting a 42-yarder.
</item 58>

<item 59>
Cowboys vs. 49ers live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-10-08T22:47:03+00:00)
7:56 p.m. — Frank Gore and Vernon Davis are in the house! A couple greats from the 49ers' last golden era under Jim Harbaugh.

Frank Gore and Vernon Davis in the building for SNF 🔥 pic.twitter.com/XMKgK4aeaF — OurSF49ers (@OurSf49ers) October 8, 2023

7:36 p.m. — CeeDee Lamb is coming off back-to-back games with only four catches. Is he due for a huge performance tonight?

7:11 p.m. — New 49ers acquisition Randy Gregory is officially inactive against his former team.

7:01 p.m. — The Eagles are going to win in Los Angeles, so the 49ers need a win to keep pace atop the NFC. After they had to play the last two NFC championship
games on the road, the No. 1 seed is undoubtedly in the back of their minds.

6:45 p.m.
</item 59>

<item 60>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
7:19 p.m. — Here is a look at the inactives on each side for the game. Demario Davis is notably active for the Saints, giving New Orleans a boost to its
defense, however, both starting tackles are out.

#Jaguars vs. #Saints inactives for Thursday Night Football, Week 7



Trevor Lawrence is officially active. pic.twitter.com/WVbHzkaxpt — FantasyPros (@FantasyProsNFL) October 19, 2023

7:05 p.m. — The Saints have had the Jaguars number historically. In seven matchups between the two franchises, New Orleans owns a record of 5-2 over
Jacksonville, and are currently on a four-game winning streak. The last time these two squads met was in 2019, with the Saints winning a defensive battle 13-9
over the Jaguars.

6:52 p.m.
</item 60>

<item 61>
Chiefs vs. Jets live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-10-01T23:47:00+00:00)
The Chiefs are down to the Jets' 13 yard line.

End of third quarter: Chiefs 20, Jets 20

10:41 p.m.: Patrick Mahomes is trying to get a drive going. The Chiefs have picked up 28 yards on six plays as we head into the fourth quarter. They will start
the final period on their own 40 yard line.

10:36 p.m.: The Chiefs' defense came up with a stop on 3rd & 11, forcing the Jets to punt. Patrick Mahomes and Kansas City will take over from its own 12 yard
line.

10:32 p.m.: Jets RB Breece Hall breaks out a 43-yard run to start the drive! And just like that, New York is into opponent territory on the KC 42.

10:24 p.m.: The Jets give the ball right back to the Chiefs following a three-and-out of their own.
</item 61>

<item 62>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
These game plans were conservative enough to signal a potential in-season quarterback change. Denver faces Green Bay and Kansas City over the next two weeks
before heading into its Week 9 bye.

5. You play to win the game, but can you win too quickly? The Giants and Vikings are test cases.

The New York Giants and Minnesota Vikings exceeded expectations under first-year head coaches in 2022. Both reached the playoffs. Both are struggling in their
second seasons, facing difficult questions about the future. Would they have been better off enjoying only moderate success early? That could depend on how well
the football leadership has communicated with ownership.

Every head coach and general manager wants to win as much as possible, but the goal is to build for the long term, which can require time to do things with
sustainability in mind. Bad teams that win right away can reset expectations for fans and ownership, making it less practical to take one step backward in the
short term for a better shot at taking two steps forward down the line.
</item 62>

<item 63>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
Cover 7 | Monday A daily NFL destination that provides in-depth analysis of football’s biggest stories. Each Monday, Mike Sando breaks down the six most
impactful takeaways from the week.

The San Francisco 49ers entered Week 6 riding a 15-game winning streak and looking unstoppable with a young quarterback, Brock Purdy, who was making the game
look easy. They exited with a 19-17 defeat at Cleveland, injuries to key players and, for the first time this season, a question mark or two.

Advertisement

With the previously unbeaten Philadelphia Eagles also losing ugly Sunday, this edition of the Pick Six column addresses key questions facing Super Bowl
favorites with one-third of the 18-week regular season nearly complete.

So far this season, we’ve seen the Miami Dolphins set NFL records for offense, only to lose by four touchdowns in their lone game against a true contender.
We’ve seen the Kansas City Chiefs win with defense, sometimes in spite of their offense. We’ve seen the Buffalo Bills incur devastating injuries.
</item 63>

<item 64>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
$28 billion. And just like that, their target will be met.

USA Today via Reuters NFL, American Football – Taylor Swift reacts while sitting next to Donna Kelce watching the Kansas City Chiefs vs Chicago Bears game
during the first half at GEHA Field at Arrowhead Stadium, Kansas City, Missouri, USA | Image Credits: Denny Medley-USA TODAY Sports/Reuters

And while analysts like Stephen A. Smith may go around telling people they should be embarrassed of themselves for getting so invested in someone else’s
relationship, it is good business for the NFL. TMZ reported that #87’s jersey sales skyrocketed 400% and his Instagram followers by 276%. Yahoo Finance reported
a 53% rise in viewership among teen girls. Who would have thought in their wildest dreams that the NFL would manage to rope in this part of the population? The
October 1 matchup between the Chiefs and the Jets drew 27 million viewers.
</item 64>

<item 65>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
It was Paulson Adebo that punched the ball out. New Orleans gets the ball right back at their own 41-yard line.

8:33 p.m. — Missed field goal! Grupe pushes his attempt to the right, and the Saints come up with nothing on their opening drive. The rookie has now missed
three of his last five kicks.

8:33 p.m. — Jacksonville blitzes on third-and-seven and the pressure forces Carr to throw the ball away. New Orleans will have to settle for a 51-yard field
goal attempt by rookie Blake Grupe.

8:29 p.m. — Carr uses his legs to pick up another first down and get across midfield. The Saints QB certainly isn't known for scrambling, but he gets the job
done by rolling out to his right and rushing for a gain of 10 yards.

8:28 p.m.
</item 65>

<item 66>
Lions vs. Packers live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-09-28T23:54:07+00:00)
Thursday's game appeared to be destined to be a showcase of quarterbacking excellence; Jared Goff and Jordan Love have proved themselves to be formidable
options under center since taking the reins of their respective offenses.

But it was the supporting cast that proved so pivotal to Thursday's result for Dan Campbell's side. David Montgomery was a nuisance, slipping through crevices
to puncture the heart of the Packers' defense. When it wasn't him, it was that receiving corp, made up of unheralded youngsters who have all come up trumps in
recent weeks.

As for Love and Co., Thursday's affair was another indication of just how much work there is to be done before they compete for the divisional crown. There were
certainly some flits of delight, throws that highlighted just how much talent Love possesses in his golden arm.

But there were low points, too, misshapen efforts that fell harmlessly to the turf, or harmfully into the opposition's hands.
</item 66>

<item 67>
Chiefs vs. Packers live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-12-03T23:00:04+00:00)
: TOUCHDOWN! And again! Loves lines one right into the path of Watson, who leaps high to rip it from the sky to add to the Packers' edge. What a showcase by
Love and what a grab by Watson.

Packers 21, Chiefs 12

10:10 p.m.: Love places a throw perfectly between triple coverage, hitting a streaking Romeo Doubs to put Green Bay on the doorstep of the end zone once more.
What a phenomenal throw by the youngster.

10:03 p.m.: Love hits Dillon out in the front, who makes his defender miss before racing beyond the marker for a first down. The first-year starter continues to
make the right play in the cold. Strong display thus far.

9:57 p.m.: TOUCHDOWN! Chiefs get into the end zone finally, courtesy of a Pacheco scamper through the midway.
</item 67>

<item 68>
Chiefs vs. Packers live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-12-03T23:00:04+00:00)
Packers 27, Chiefs 19

11:12 p.m.: Love takes a sack 10 yards behind the line-of-scrimmage, setting up a rather difficult 48-yard attempt for Carlson on fourth down. The Packers
desperately need their rookie kicker to come through in the clutch.

11:11 p.m.: Watson goes down with yet another injury. This one looked like it could be a hamstring niggle. Really unfortunate end to the game for the
second-year wideout, who was enjoying one of the best games of his young career.

10:59 p.m.: INTERCEPTION! It looked like the Chiefs were on the brink of another lengthy drive. At least until Mahomes tossed a pass toward Packers corner
Keisean Nixon. The noted return man pulled down an over-the-shoulder grab to break Missourians' hearts. What a grab. What a moment!

10:53 p.m.: FIELD GOAL!
</item 68>

<item 69>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
The two-minute warning hits with the Saints having the ball at the Jaguars' 41-yard line.

Jaguars 31, Saints 24

11:12 p.m. — Touchdown! Kirk sends the SuperDome into silence, as he takes a short-yard pass from Lawrence and weaves through the Saints defense for a 44-yard
touchdown. Jacksonville finally cracks through a New Orleans defense that had its number in the second half to retake the lead with 3:08 to go.

Christian Kirk is fast and the Jaguars have the lead 💯#JAXvsNO on Prime Video

Also available on #NFLPlus https://t.co/89nUeCngbn pic.twitter.com/SQfWTMpTUg — NFL (@NFL) October 20, 2023

11:06 p.m. — Just like that, the Saints are forced to punt after three plays, but the concern is Carr.
</item 69>

<item 70>
Chiefs vs. Jets live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-10-01T23:47:00+00:00)
Just when you thought the Chiefs were going to march into MetLife Stadium and cruise to a victory, the Jets threw a vicious counterpunch to make for an
interesting "Sunday Night Football" game.

Trailing by as much as 17 points, New York was able to tie the game at 20 heading into the fourth quarter. The Chiefs took the lead on a field goal early in the
final frame and a crucial turnover from Jets QB Zach Wilson eventually decided the fate of the game as Kansas City did not give the ball back to earn the win,
23-20.

Chiefs star QB Patrick Mahomes did not have his best game — throwing for just 200 yards and one touchdown to two interceptions — but he made clutch plays in the
game's biggest moments to come away with a victory. Wilson had one of his best games as a pro, throwing for 245 yards and two touchdowns.

Despite the commotion surrounding Taylor Swift's attendance, Travis Kelce had a relatively quiet game with six receptions for 60 yards.
</item 70>

<item 71>
Chiefs vs. Packers live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-12-03T23:00:04+00:00)
Cris Collinsworth (color analyst) returns to the fore, joining lead broadcaster Mike Tirico and sideline reporter Melissa Stark.

Cord-cutters can find the action on Peacock or Fubo, which offers a free trial.

Viewers in Canada can watch on DAZN, which carries every NFL game, or on TSN 1/4.

Chiefs vs. Packers start time

Date : Sunday, Dec. 3

: Sunday, Dec. 3 Start time: 8:20 p.m. ET

The Chiefs and Packers will clash at Lambeau Field in Green Bay, with kickoff slated for 8:20 p.m. ET.
</item 71>

<item 72>
Christmas Day preview: 49ers, Ravens square off in potential Super Bowl sneak peek (Yardbarker, 2023-12-24T23:34:39+00:00)
Christmas Day isn't just for the NBA, as the NFL is set to air an exciting triple-header featuring fierce division clashes and a highly anticipated matchup we
could see again on Super Bowl Sunday. Here are the top players and storylines to monitor for Monday's slate.

Las Vegas Raiders (6-8) at Kansas City Chiefs (9-5) | 1 p.m. ET

New chapter in Patrick Mahomes-Maxx Crosby rivalry: This hasn't been as much of a rivalry between the teams as of late, with Kansas City holding a 10-1 record
over the Raiders since Mahomes became its starting quarterback. Yet it has sparked an exciting feud between the two-time Super Bowl MVP and the two-time Pro
Bowler Crosby, who has five sacks in nine career games against the Chiefs.

Mahomes and Crosby might not like facing one another, though it's clear there's mutual respect between the two, which only makes their rivalry more intriguing
to watch.

Can Raiders QB Aidan O’Connell earn next season’s starting job?
</item 72>

<item 73>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
The NFL agreed to a deal with the streaming giant to make it the home of the package for 11 years, so those looking to watch "TNF" nationally will need a
subscription to Amazon Prime to watch the games.

That said, those in the local markets of the teams playing on "Thursday Night Football" can watch the contests without subscriptions to Amazon. CBS affiliate
WJAX (Channel 47) will career the game to those in the Jacksonville area while viewers in the New Orleans market can catch the program on WDSU (Channel 6), an
NBC affiliate.

Amazon's broadcast crew for "Thursday Night Football" will consist of Al Michaels (play-by-play), Kirk Herbstreit (color commentary) and Kaylee Hartung
(sideline reporter). The trio is in their second season working together.

Viewers in Canada will not have to have Amazon Prime to access "Thursday Night Football" in 2023. They will be able to watch the games on DAZN.
</item 73>

<item 74>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
10:25 p.m. — This has been by far the Saints' best drives, and it's been up-tempo with Carr getting the ball quickly out of his hands.

10:17 p.m. — After the pick-six, Carr completes six passes in a row, and the Saints have made their way swiftly into Jacksonville territory.

Jaguars 24, Saints 9

10:17 p.m. — Pick-six! The woes on the New Orleans offense continue, as Carr forces a throw on third that's deflected up in the air and into the arms of Foye
Oluokun. The Jaguars linebacker sprints all the way to the end zone, diving for the pylon. It's getting real ugly on the Saints side, with a frustrated Carr
looking completely out of sync with his weapons.
</item 74>

<item 75>
Chiefs vs. Jets live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-10-01T23:47:00+00:00)
10:09 p.m.: Zach Wilson has the Jets' offense moving! He found TE Ty Conklin on a 25-yard pass to get the second half started, then dished a 12-yard pass to WR
Allen Lazard to pick up back-to-back first downs.

Halftime: Chiefs 20, Jets 12

9:53 p.m.: Things you'd have to see to believe: Zach Wilson outplaying Patrick Mahomes in the first half.

Wilson is 18-for-26 with 141 yards, one passing touchdown, zero interceptions and a 95.2 QBR. Mahomes is 8-for-16 with 135 yards, one passing touchdown, two
interceptions and a 60.2 QBR.

9:52 p.m.: The Jets attempted a Hail Mary to end the half but Zach Wilson was sacked by Chiefs DE Chris Jones.

9:49 p.m.: INTERCEPTION! Jets LB CJ Mosley picks off Patrick Mahomes on the first play of the drive.
</item 75>

<item 76>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
But they also haven’t really beaten anyone. They were down 14 points to Carolina. Do you think they are coming back from 13 down against Philly? In my opinion,
no.”

Advertisement

• Dallas Cowboys: Is this team any better than previous Dallas teams that fell short?

What I think: It’s a tough time to evaluate the Cowboys fairly because they were so bad against San Francisco on a big stage in their most recent game. I just
don’t see where Dallas is better or going to get considerably better, especially on offense. And every time they enjoy success, they seem to enjoy it a little
too much. That is a reflection of their owner.

Exec comment: “Run defense and consistency on defense, and then offensively, what is their identity? They just are not very good. Their best games are when they
play great defense and get turnovers, but that is not going to happen enough, especially against the good teams.”

• Detroit Lions: Have they fixed their defense?
</item 76>

<item 77>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
• Detroit Lions: Have they fixed their defense?

What I think: The Lions are 11.3 EPA per game better on defense from last season to this season, the second-largest gain for any team since last season. The
schedule has something to do with that, but the 2022 defense was so bad, it couldn’t stop Carolina. Detroit will win the NFC North and return to the playoffs,
which will make this season successful no matter what happens from there. But we won’t find out until the postseason just how much better the defense might be,
because the remaining schedule features so many weak offenses. That includes Chicago twice, Green Bay, Denver and Las Vegas.

Exec comment: “Yes, I do buy them. This is a league full of teams who do not really know who they are week to week. Detroit knows who they are, and they play to
their identity. Anytime you know who you are and play to that style, you have a chance to be dangerous.”
</item 77>

<item 78>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
Especially when you face a defensive coordinator who says, ‘You show me you can beat me throwing the ball outside the numbers — best of luck, and to do that,
you are going to have to take a five-step drop and I’m going to have Myles Garrett chasing you every play.'”

Advertisement

• Kansas City Chiefs: Is the explosive passing game gone for good?

What I think: The Chiefs have never scored less per game on offense through six games or a full season since Patrick Mahomes became their quarterback. They have
also never enjoyed larger average point differentials (9.8 per game), because their defense is so much better. I think the pass offense will become slightly
more explosive as Mahomes gets reps with his receivers, but I’m not expecting a huge shift.

The Chiefs are averaging 9.5 plays per touchdown drive when starting at least 70 yards from the opponent’s goal line, per TruMedia.
</item 78>

<item 79>
Raiders vs. Lions live score, updates, highlights from NFL 'Monday Night Football' game (Sporting News, 2023-10-30T22:20:03+00:00)
The fans don't like it.

9:26 p.m. — There's a welcomed sight for Lions fans: Goff hits Jameson Williams for a 22-yard gain. Williams was held without a catch despite six targets in
Baltimore last week.

9:25 p.m. — Crosby is doing so much more than just getting to the quarterback tonight. He wraps up Gibbs, the third time tonight he's had an explosive play on a
ball-carrier.

9:21 p.m. TOUCHDOWN — That was a statement drive by the Raiders. Jacobs looked like the dominant runner he was last season and takes it in himself for the
game's first touchdown.

9:20 p.m. — Davante Adams doesn't have a single catch tonight, but Jacobs has 12 touches. Right now, it's starting to work. The Raiders are set up with 1st &
Goal.

9:19 p.m. — The Raiders are quickly into the red zone after another nice gain for Josh Jacobs.
</item 79>

<item 80>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
The Saints cut into the Jags' lead, making it a one-score content again.

10:06 p.m. — After Hill got the Saints down to the Jacksonville 23, a penalty on second down pushes New Orleans 10 yards back, and the offense can't move the
chains. Once again, the Saints have to kick a field field.

10:02 p.m. — Taysom Hill hasn't been used really at all this game, but the QB/TE hybrid keeps a read option and barrels for a gain of six yards, down to the
Jacksonville 23. For the first time since the opening drive, the Saints have been able to pick up multiple first downs and drive down the field, getting close
to the red zone.

Taysom Hill still showing he can do a little bit of everything.
</item 80>

<item 81>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
9:35 p.m. — The Saints stop the Jaguars on third down, forcing yet another punt.

9:32 p.m. — Two completions, two first downs for the Jaguars. Most importantly, Kirk and Engram both got out of bounds, stopping the clock. The Jaguars have all
three timeouts with under two minutes to go.

Jaguars 14, Saints 6

9:29 p.m. — Field goal! Grupe hits his second field goal of the night, and the Saints add another three points to their score.

9:29 p.m. — New Orleans electing for the points, as Grupe comes out for a 35-yard attempt.

9:26 p.m. — The third down struggles continue for the Saints. Carr scrambles on third-and-eight, but only picks up three yards. It's clear that Carr and his
receivers aren't quite on the same page.
</item 81>

<item 82>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
The Eagles come to mind after falling 20-14 to the Jets.

Most would agree teams have gotten smarter in their handling of fourth-down situations, going for it when it makes sense, instead of punting almost out of
habit. Making the aggressive play to win can absolutely be the smart play, regardless of results. It’s progress when teams seriously wrestle with these
questions, not just on fourth down, but in all aspects of their strategy.

But when the Eagles tossed a killer interception on third-and-9 from their own 46-yard line while protecting a 14-12 lead against the Jets with two minutes left
in the fourth quarter, a longtime NFL exec reached out with a question: “Have we come too far with coaches wanting to ‘win’ the game instead of sometimes being
more traditional?”

His point: Philadelphia could have run the ball on third-and-9, then punted from around midfield.
</item 82>

<item 83>
Chiefs vs. Packers live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-12-03T23:00:04+00:00)
The umpires fell silent.

If that weren't enough, Owens then barged into Kelce's back on the final play of the game and Mahomes' Hail Mary tumbled onto the turf. And like the previous
play, the contact went unrecognized by the zebras.

It was a sorry end to an enthralling contest. Love and Mahomes dueled like gladiators, each painting pictures atop the verdant green canvas.

Love was the better man on the day. He completed 25-of-36 passes for 267 yards, three touchdowns and no interceptions. It's his fourth game with three
touchdowns and no interceptions this year. That's tied for most in the league.

MORE: Watch Chiefs vs. Packers live with Fubo (free trial)

It was beautiful, chaotic, messy and eye-catching. Above all else, it was cold. And although there are a number of ballads to be written about the calls that
could have been, for now, the Packers won't care.
</item 83>

<item 84>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
From Colin Kaepernick taking a knee during the national anthem to protest against racism, to domestic violence by players, to the Deflategate and Bountygate
scandals. But there have been bigger crises as well. The Union of Concerned Scientists accused the NFL of trying to intimidate scientists studying the link
between CTE and pro football. The NFL is already way past other leagues in terms of revenue, and now with the pivotal shift in its strategy, “America’s favorite
pastime” is on its way to world domination.

ADVERTISEMENT Article continues below this ad

Editorial Disclaimer: The views expressed are those of the author and do not necessarily reflect the views of EssentiallySports.

Watch This Story: Will Patrick Mahomes Eclipse Tom Brady as the NFL Goat? Travis Kelce Responds
</item 84>

<item 85>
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
</item 85>

<item 86>
Lions vs. Packers live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-09-28T23:54:07+00:00)
Sideline reporter Kaylee Hartung will offer updates throughout the affair.

Fans in the Detroit and Green Bay markets can watch the Amazon broadcast over the air on local channels.

Those in Canada can stream it on DAZN, which carries every NFL game all season.
</item 86>

<item 87>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
The Jaguars get the bal at their own 44.

9:05 p.m. — Darious Williams bats away a third down pass attempt to Michael Thomas, but Dennis Allen is staying aggressive, keeping the offense out on
fourth-and-three.

9:03 p.m. — An 18-yard completion from Carr to Foster Moreau brings the Saints to their own 48-yard line.

Jaguars 14, Saints 3

8:58 p.m. — Touchdown! Etienne Jr. takes a pitch and races 17 yards down the sideline for the score, his second TD of the game. The running back has found the
end zone six times in his last three games, as Jacksonville extends its lead early in the second quarter.

8:57 p.m. — If the knee is bothering Lawrence, it's hard to tell. The Jaguars QB escapes pressure in the pocket and takes off down field for a run of 26 yards,
the second-longest run of his career.
</item 87>

<item 88>
Chiefs vs. Jets live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-10-01T23:47:00+00:00)
Chiefs' offensive lineman Trey Smith threw an incredible block as a pulling guard, clearing a runway for Pacheco to waltz into the end zone.

8:34 p.m.: That's a quick three-and-out for the Jets' offense. New York came out throwing but Zach Wilson could only connect on one of three attempts to star WR
Garrett Wilson. The Chiefs will take over from their own 31 yard line with 10:35 to play in the first.

Chiefs 3, Jets 0

8:28 p.m.: FIELD GOAL. Harrison Butker gets the Chiefs on the board with a 37-yarder. Kansas City was moving the ball with little resistance on an eight-play,
57-yard drive before the Jets' defense held strong in the red zone. Patrick Mahomes has already found Travis Kelce for two receptions and 29 yards.

8:23 p.m.: The Chiefs will receive to start the game.

Pregame

6:08 p.m.
</item 88>

<item 89>
Chiefs vs. Packers live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-12-03T23:00:04+00:00)
📺: @NBC & @Peacock pic.twitter.com/phvMXDOH8s — Sunday Night Football on NBC (@SNFonNBC) December 4, 2023

Taylor Swift and Brittany Mahomes are cheering on the Chiefs in Green Bay! #ChiefsKingdom



📺: @NBC & @Peacock pic.twitter.com/phvMXDOH8s — Sunday Night Football on NBC (@SNFonNBC) December 4, 2023

What channel is Chiefs vs. Packers on today?

TV channel : NBC (U.S.) | TSN 1/4 (Canada)

: NBC (U.S.) | TSN 1/4 (Canada) Live stream: Peacock, Fubo (U.S.) | DAZN (Canada)

Per usual, this week's edition of 'Sunday Night Football' will be broadcast on NBC.
</item 89>

<item 90>
Chiefs vs. Packers live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-12-03T23:00:04+00:00)
First NFL TD for Ben Sims ✅

First Lambeau Leap for Ben Sims ✅



📺: #KCvsGB on NBC

📱: Stream on #NFLPlus https://t.co/CQH1cx3gZS pic.twitter.com/VBgaxibcsI — NFL (@NFL) December 4, 2023

Packers 7, Chiefs 0

8:35 p.m.: Dontayvion Wicks makes the catch though traffic, racing beyond the first down marker to bring Green Bay on the cusp of the end zone.

8:28 p.m.: A.J. Dillon bursts through the mire to pick up the first down on third-and-short. Decent start for the Packers so far, who have climbed down the
gridiron with relative ease in the opening few minutes.

8:26 p.m.: Wonderful pitch and catch between Love and one of his favorite targets, Christian Watson. Good for a 20-yard gain.
</item 90>

<item 91>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
11:21 p.m. — Oh, so close for Moreau. On third-and-goal, the tight end is left wide open in the back left corner, Carr finds him, but it goes off Moreau's
fingertips and incomplete. It'll be fourth down for the Saints with 25 seconds left.

11:19 p.m. — After an Olave catch picks up eight, Kamara rushes for four to get the Saints to the six-yard line. There's under a minute left in regulation with
the Saints down seven.

11:17 p.m. — Kamara has been excellent tonight for the Saints, in both the passing and running game. He takes a handoff for 18 yards, giving New Orleans a first
down at the Jacksonville 18-yard line.

11:12 p.m. — Carr hits Hill for 18 yards, then tosses two dump offs to Kamara for gains of nine and seven.
</item 91>

<item 92>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
get nothing generated and the drive ends in a three-and-out. Carr tried his first deep ball of the night, but it appeared Olave pulled up on the route,
increasing the frustration of the Saints QB.

10:42 p.m. — Once again, it's the Saints defense that comes through for New Orleans. The unit gets Lawrence to scramble twice, but the Jaguars can't come up
with a first down and are forced to punt. The only reason why the Saints are still in this game is because of Allen's defense.

Jaguars 24, Saints 16

10:38 p.m. — Touchdown! Hill, who got the Saints near the goal line, punches it in from a yard out, thanks to an excellent block from defensive lineman Khalen
Saunders. By far, the best drive of the night for New Orleans, and the offense converts on fourth down to six points.
</item 92>

<item 93>
Chiefs vs. Jets live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-10-01T23:47:00+00:00)
: The Chiefs will receive to start the game.

Pregame

6:08 p.m.: It's all business for defending NFL MVP Patrick Mahomes.

6:07 p.m.: For the first time since his season-ending injury, Aaron Rodgers will be back on the sidelines with the Jets tonight.

6:05 p.m.: For those who are interested in this kind of stuff — Taylor Swift will be joining Travis Kelce's mom, Donna, in a box for "Sunday Night Football,"
per ESPN's Adam Schefter.

What channel is Chiefs vs. Jets on today?

Game: Chiefs vs. Jets

Chiefs vs. Jets Date: Sunday, Oct. 1

Sunday, Oct. 1 TV channel: NBC

NBC Live stream: Peacock | NBCSports.com | Fubo (U.S.) | DAZN (Canada)

The Sunday night game between the Chiefs and Jets can be seen on NBC, which has long held the broadcast rights to "Sunday Night Football."
</item 93>

<item 94>
Chiefs vs. Packers live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-12-03T23:00:04+00:00)
They're back in the postseason race, all on the back of their lithe young hurler.

Miss any of the game? The Sporting News tracked live updates from Sunday's clash under the lights at Lambeau Field below.

Chiefs vs. Packers final score

Q1 Q2 Q3 Q4 Final Chiefs 3 3 6 7 19 Packers 7 7 7 6 27

Chiefs vs. Packers results, highlights from 'Sunday Night Football'

(All times Eastern)

11:28 p.m.: Game. Set. Match. Mahomes' Hail Mary falls harmlessly to the turf, giving the Packers a much-needed win. What a game!

11:25 p.m.: Proper make-up call by the referees there, as Valdez-Scantling was almost certainly impeded illegally while streaking down the field. Should've been
a pass interference. It wasn't, though.
</item 94>

<item 95>
Travis Kelce admits the NFL is overdoing it with their Taylor Swift coverage (The Independent - Life and Style, 2023-10-04T19:58:00+00:00)
“The Taylor Swift and Travis Kelce news has been a pop cultural moment we’ve leaned into in real time, as it’s an intersection of sport and entertainment, and
we’ve seen an incredible amount of positivity around the sport.”

“The vast majority of our content has remained focused on the game, our players and variety of other initiatives, including our Toy Story Funday Football
alt-cast, the international games and more,” they continued.
</item 95>

<item 96>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
They are gaining more than 15 yards on just 11 percent of pass plays, down from 21 percent through six games last season and 19 percent for 2022 overall. Jalen
Hurts, A.J. Brown, DeVonta Smith and Dallas Goedert are still on the team, so I’m inclined to trust the production will return. But there’s also a lingering
fear defenses have caught up to aspects of the Eagles’ scheme. Does Philly have a counterpunch?

Advertisement

Exec comment: “People are going to crush Hurts and the offense. They are just churning the clock so much. It just feels like they are imposing their will on
teams through the run game and through their short passing and it just hasn’t taken off from an explosive passing standpoint, so when they play a team that can
move the ball on them through the air, it presents some challenges.”
</item 96>

<item 97>
Chiefs vs. Jets live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-10-01T23:47:00+00:00)
The game will be played at 8:20 p.m. local time in New Jersey while the contest will start at 7:20 p.m. local time for those in Kansas City, which is located in
the Central time zone.

Kansas City is looking to win its third straight game after a season-opening loss to the Lions. Meanwhile, the Jets will be hoping to avoid dropping their third
straight after a Week 1 win over the Bills.
</item 97>

<item 98>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
• Baltimore Ravens: Are the Ravens better off shifting to more of a pass-oriented offense?

What I think: Baltimore has never scored fewer points or amassed less offensive EPA through the first six games of a season with Lamar Jackson in the lineup.
The schedule and injuries have played roles, but with the Ravens shifting toward a more conventional pass offense, are the explosive quarterback runs mostly in
the past? Jackson has one rush longer than 20 yards (he’s had four or five by now previously). He’s gaining at least eight yards on 15 percent of carries, half
his previous rate. I’m not expecting a consistent precision passing game to suddenly materialize. Will this new offense be tougher to defend?

Advertisement

Exec comment: “The defense keeps them in it, but I don’t necessarily think this offensive change is going to make them any better when it counts. Lamar Jackson
does not appear as dynamic as a runner, but in this offense, he does not need to be.
</item 98>

<item 99>
Chiefs vs. Packers live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-12-03T23:00:04+00:00)
Should've been a pass interference. It wasn't, though. And now, Kansas City could be on the brink of losing.

11:22 p.m.: Whole lot of laundry left back on the field. Looked like Rashee Rice may have fumbled the rock while scampering down the field. However, he was
ruled down with contact. At which point Pacheco threw a punch at Nixon, prompting an ejection. Nice...

11:18 p.m.: Referees make a baffling unnecessary roughness call on Jonathan Owens, gifting the Chiefs an extra 20 yards. That could prove vital.

11:14 p.m.: FIELD GOAL! And it's good! Right down the middle! What a kick by Carlson. Packers lead grows back to eight.

Packers 27, Chiefs 19

11:12 p.m.
</item 99>

<item 100>
Patriots vs. Broncos live score, updates, highlights from NFL Sunday night football game (Sporting News, 2023-12-24T23:00:03+00:00)
Broncos quarterback Russell Wilson had seemed to be experiencing a bit of a resurgence in his first year playing under head coach Sean Payton, but there have
continued to be some ups and downs. Wilson finished out this one 25-of-37 for 238 yards with two touchdowns.

He faced a Patriots defense that is among the better ones in the league, hardly like its offense has been for the better part of the year. The offense ranked
28th in the league heading into the game. However, the Patriots had one of their better showings on that side of the ball as they totaled 289 yards with 23
points.

The Broncos' loss puts their playoff hopes on ice at 7-8, though Denver isn't formally eliminated quite yet. The Patriots moved to 4-11 but hurt their draft
positioning in the process.

MORE: Updated 2024 NFL Draft order after Patriots win

The Sporting News tracked live scoring updates and highlights for Patriots vs. Broncos on Sunday night.
</item 100>
=== END ITEM id=1f2be26fe80cb302 ===
