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

=== ITEM id=a8d1bc3eead136b7 ===
Gold sentences and facts:
Sentence 0: 8:31 p.m.: This time, Jones is halted almost as soon as he picked up the handoff from Williams, getting brought down by JD Bertrand for a loss of four and giving the Fighting Irish the ball at their own 33.
  Fact 0.0: At 8:31 p.m., Jones was halted almost as soon as he picked up the handoff from Williams.
  Fact 0.1: JD Bertrand brought Jones down for a loss of four.
  Fact 0.2: This gave the Fighting Irish the ball at their own 33.
Sentence 1: While he got the ball with his tackle, he followed through with extreme force straight onto both of Sterling's legs, and referee Michael Oliver was sent to the monitor.
  Fact 1.0: While making the tackle, the player who got the ball followed through with extreme force straight onto both of Sterling's legs.
  Fact 1.1: Referee Michael Oliver was sent to the monitor.

Retrieved items:
<item 1>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
It's clear that Carr and his receivers aren't quite on the same page. As the two-minute warning hits, it will be fourth-and-five for the Saints.

9:24 p.m. — This time, Allen's aggressive decision works, as the Saints get the first down thanks to a 17-yard catch and run by Kamara.

9:23 p.m. — The boos are raining down at the SuperDome, as it's another failed third down for the Saints. However, they are going to go for it on
fourth-and-three.

9:20 p.m. — The Saints defense comes through again for Dennis Allen and Co., forcing the second-straight, three-and-out for the Jaguars. A bad penalty by
Antonio Johnson on the punt gives the Saints extra yards, as he runs into returner Rashid Shaheed. It's a 15-yard penalty, and New Orleans starts at the
Jacksonville 46-yard line.

9:15 p.m.
</item 1>

<item 2>
Ten Hag demands both positivity and pragmatism from erratic Onana (The Guardian, 2023-10-28T21:30:25+00:00)
“Certain things [here] are different,” shrugs Ten Hag when asked why the No 1 is taking time to settle in England. “OK it is 11-v-11, and it is about attacking,
defending, transition. But there is more: the approach to the game, the speed of the game, the intensity. The varieties in styles. So there is absolutely a
difference and players need to adjust, need time to do so.”

Last season’s derby at Old Trafford ended in a 2-1 win for United. Bruno Fernandes’s equaliser was controversial with Marcus Rashford offside but not so the
goal was chalked off as he had not touched the ball. So far this term the captain has scored two goals in 12 United appearances and Ten Hag has no doubt he can
be a major factor in Sunday’s showdown.

“If he does [score] again, I’ll be happy,” the manager says. “Bruno is an [effective] player when we have a lot of the ball.
</item 2>

<item 3>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
'Tis the season for horrors, and the Jaguars left New Orleans surviving a late scare against the Saints on "Thursday Night Football." '

Jacksonville improved to 5-2 on the season, as Doug Pederson's crew held off a late comeback attempt from New Orleans, emerging with a 31-24 victory. The win
pushes the Jaguars' winning streak to four games, while the loss dropped the Saints' record to 3-4.

The Jaguars controlled a majority of the game, getting out to an early lead in the first half and entering the fourth quarter up 24-9. At the time, the Saints
offense was completely out of sync, as quarterback Derek Carr had just thrown a pick-six to Foye Oluokun and was struggling to connect with any of his key
weapons, outside of running back Alvin Kamara.

However, Trevor Lawrence and the Jags let the Saints stick around, failing to put away the opposition.
</item 3>

<item 4>
NFL roundup: Pats hit new low as Lions reach 9-3 for first time since 1962 (The Guardian, 2023-12-03T22:11:26+00:00)
Brock Purdy threw for 314 yards and four touchdowns, Deebo Samuel scored three TDs and Eagles quarterback Jalen Hurts was checked for a concussion in the San
Francisco 49ers’ 42-19 win over Philadelphia on Sunday.

The fiery NFC championship game rematch also featured 49ers’ touchdowns on six straight possessions and a pair of ejections that showed this year’s title game
may not run again through Philly, after all.

49ers' Dre Greenlaw has been disqualified from tonight's game after this incident on the Eagles sideline. pic.twitter.com/2N4W17N8u9 — FOX Sports: NFL
(@NFLonFOX) December 3, 2023

The 49ers (9-3) left Philly 10 months ago battered in the NFC championship game behind injuries to Purdy and his backup, and they never stood a chance in a 31-7
loss.
</item 4>

<item 5>
Fantasy Football RB Rankings Week 12: Who to start, best sleepers at running back (Sporting News, 2023-11-21T21:33:00+00:00)
49ers

26 Javonte Williams, Broncos vs. Browns

27 AJ Dillon, Packers @ Lions

28 Jerome Ford, Browns @ Broncos

29 Devin Singletary, Texans vs. Jaguars

30 Kareem Hunt, Browns @ Broncos

31 James Cook, Bills @ Eagles

32 Jaylen Warren, Steelers @ Bengals

33 Najee Harris, Steelers @ Bengals

34 Khalil Herbert, Bears @ Vikings

35 Tyler Allgeier, Falcons vs. Saints

36 Chuba Hubbard, Panthers @ Titans

37 Ezekiel Elliott, Patriots @ Giants

38 Latavius Murray, Bills @ Eagles

39 Roschon Johnson, Bears @ Vikings

40 Joshua Kelley, Chargers vs. Ravens

41 Keaton Mitchell, Ravens @ Chargers

42 Ty Chandler, Vikings vs. Bears

43 Dameon Pierce, Texans vs.
</item 5>

<item 6>
Lions vs. Packers live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-09-28T23:54:07+00:00)
11:11 p.m.: FIELD GOAL! Carlson's try from distance makes the deficit two possessions.

11:08 p.m.: Not so fast. ... A quick three-and-out gives Green Bay a glimmer. That glimmer grows even brighter after an impressive return by Keisean Nixon.
Let's see what they can do with 3:30 left.

11:04 p.m.: INTERCEPTION! That's wraps. Love misses his target, instead finding the mitts of Jacobs for his second pick of the day. Strong showing by this
Detroit defense. And that should put things to bed.

10:54 p.m.: TOUCHDOWN! Walker's penalty proves vital as Montgomery finds pay dirt from a couple yards out on fourth down. Gutsy call by Campbell. And one that
pays off in spades for Detroit, which extends its lead to 17.

Lions 34, Packers 17

10:50 p.m.
</item 6>

<item 7>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
TOUCHDOWNS: Harris has zero. Somehow it gets worse: He has one carry inside the 15-yard line. The Steelers have run the second-fewest red-zone plays (18, one
more than New England) and second-fewest plays inside the 5-yard line (two, one more than New England). The Steelers have played four games! This is nuts.

RAVENS: Have yet to allow a rushing score to a running back this year. They've been otherwise solid against RBs, holding them to 4.0 yards per carry on the
season and roughly league-average in other metrics including missed tackles (15).
</item 7>

<item 8>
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
</item 8>

<item 9>
VAR apology list in Premier League: Updated list of PGMOL apologies for referee mistakes in English football (Sporting News, 2023-09-30T21:27:02+00:00)
John Brooks was taken off VAR duty for two games after he drew the offside line in the wrong place, denying Brighton's Pervis Estupinan a goal.

Aston Villa 3-1 Manchester United: November 6, 2022

Lucas Digne's free-kick was one of the highlights in Aston Villa's victory over Man United, but a post-match review showed he received additional help following
a mistake from the referee.

The Red Devils' wall was set more than 10 yards behind the ball, allowing Digne more room to find the back of the net.

Nottingham Forest 2-2 Brentford: November 5, 2022

Brentford were awarded a penalty after a collision between Dean Henderson and Yoane Wissa. Replays showed that Wissa initiated the contact, but Brentford were
still given the spot-kick.

This forced Webb to apologise to Forest after the match.
</item 9>

<item 10>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
9:35 p.m. — The Saints stop the Jaguars on third down, forcing yet another punt.

9:32 p.m. — Two completions, two first downs for the Jaguars. Most importantly, Kirk and Engram both got out of bounds, stopping the clock. The Jaguars have all
three timeouts with under two minutes to go.

Jaguars 14, Saints 6

9:29 p.m. — Field goal! Grupe hits his second field goal of the night, and the Saints add another three points to their score.

9:29 p.m. — New Orleans electing for the points, as Grupe comes out for a 35-yard attempt.

9:26 p.m. — The third down struggles continue for the Saints. Carr scrambles on third-and-eight, but only picks up three yards. It's clear that Carr and his
receivers aren't quite on the same page.
</item 10>

<item 11>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
He dapped up trainers + QB Mike McCoy with smile headed back into locker room. pic.twitter.com/CDV5prPTeu — Cameron Wolfe (@CameronWolfe) October 19, 2023

6:26 p.m. — Doug Pederson said earlier on Thursday that he expects QB Trevor Lawrence to start tonight, pending a pregame workout. Lawrence is now going through
that regiment, so we'll see what the call is.

Trevor Lawrence doing dropbacks and throwing during pregame workout. Moving well. Jaguars HC Doug Pederson is watching from a distance without much worry.
pic.twitter.com/rsVQDKp4Af — Cameron Wolfe (@CameronWolfe) October 19, 2023

What time is Jaguars vs. Saints tonight?

Date : Thursday, Oct. 19

: Thursday, Oct. 19 Time: 8:15 p.m. ET (7:15 p.m.
</item 11>

<item 12>
Fantasy Football RB Rankings Week 14: Who to start, best sleepers at running back (Sporting News, 2023-12-07T22:07:00+00:00)
Lions

41 Devin Singletary, Texans @ Jets

42 Dalvin Cook, Jets vs. Texans

43 Zach Charbonnet, Seahawks @ 49ers

44 Chase Brown, Bengals vs. Colts

45 D'Ernest Johnson, Jaguars @ Browns

46 Miles Sanders, Panthers @ Saints

47 Joshua Kelley, Chargers vs. Broncos

48 Royce Freeman, Rams @ Ravens

49 Jaleel McLaughlin, Broncos @ Chargers

50 Jeff Wilson Jr., Dolphins vs. Titans

51 Ty Chandler, Vikings @ Raiders

52 Justice Hill, Ravens vs. Rams

53 Khalil Herbert, Bears vs. Lions

54 Latavius Murray, Bills @ Chiefs

55 Cordarrelle Patterson, Falcons vs. Buccaneers

56 Kenneth Gainwell, Eagles @ Cowboys

57 Tank Bigsby, Jaguars @ Browns

58 Rico Dowdle, Cowboys vs.
</item 12>

<item 13>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
7:19 p.m. — Here is a look at the inactives on each side for the game. Demario Davis is notably active for the Saints, giving New Orleans a boost to its
defense, however, both starting tackles are out.

#Jaguars vs. #Saints inactives for Thursday Night Football, Week 7



Trevor Lawrence is officially active. pic.twitter.com/WVbHzkaxpt — FantasyPros (@FantasyProsNFL) October 19, 2023

7:05 p.m. — The Saints have had the Jaguars number historically. In seven matchups between the two franchises, New Orleans owns a record of 5-2 over
Jacksonville, and are currently on a four-game winning streak. The last time these two squads met was in 2019, with the Saints winning a defensive battle 13-9
over the Jaguars.

6:52 p.m.
</item 13>

<item 14>
USA vs Germany player ratings: USMNT defensive errors blight positive performance by Pulisic, Weah (Sporting News, 2023-10-14T22:46:31+00:00)
He featured his usual pressing, and came close to scoring once on a messy chance that Germany just barely managed to clear, but otherwise he didn't quite cause
the opposing back line problems to open spaces up for teammates.

75th min: Johnny Cardoso — 6

Johnny Cardoso only had 15 minutes at the end to showcase his abilities, but it begged the question why he or Lennard Maloney weren't the ones introduced at
halftime instead of Luca de la Torre. Cardoso lost possession just once in his 10 touches and completed a tackle, although he was also dribbled past a few times
as well.

75th min: Kevin Paredes — 5

With 10 touches in his 15 minutes of action towards the end of a mucked up game of numerous substitutions, Kevin Paredes didn't stand out, losing possession
four times and completing four passes. Tough to evaluate his time on the field, but he didn't stand out.
</item 14>

<item 15>
Jets vs. Raiders live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-12T23:30:03+00:00)
Jamien Sherwood forces the fumble and the Jets take over!



📺: #NYJvsLV on NBC

📱: Stream on #NFLPlus https://t.co/lfCP1NFAnO pic.twitter.com/g9gWv0UKIT — NFL (@NFL) November 13, 2023

11:01 p.m.: Zamir White gets his first carry of the day and appears to lose the football after gaining five, but the Raiders recover it. Jacobs gets the next
handoff and appeared to be bottled up, but the line pushes him ahead for seven yards for a first down up to the Jets 29. Las Vegas grinding away the clock now
with 6:14 left to play.

11 p.m.: Gutsy call by Pierce and the Raiders, who fake a sneak and instead hand the ball off to Carter, who races around the left end and speeds past the
defense for 15 yards and a first down up to the Jets 41.

15 yards on 4th and inches. That equals a first down.
</item 15>

<item 16>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
The only rush defense metrics they're not top-five in are Defensive Rush EPA (just below league average), yards before contact per rush (0.88 yards, they're
sixth), yards after contact per rush (2.80, just above league average). They even lead the NFL in fewest missed tackles. Tony Pollard had an 8-29-0 rushing stat
line against them last week.

WHAT ABOUT THROUGH THE AIR? Even though the 49ers see the fifth-most RB targets per game, they're better than league average in catch rate allowed (75%) and
top-10 in both yards per catch (5.7) and YAC/reception (6.10) allowed to running backs. Pollard caught 4 of 5 passes for 35 yards last week.

P.J. WALKER: Has thrown 17.2% of his career pass attempts to running backs.
</item 16>

<item 17>
Fantasy Football WR PPR Rankings Week 14: Who to start, best sleepers at wide receiver (Sporting News, 2023-12-07T22:11:00+00:00)
Panthers

16 DK Metcalf, Seahawks @ 49ers

17 Garrett Wilson, Jets vs. Texans

18 DeVonta Smith, Eagles @ Cowboys

19 DJ Moore, Bears vs. Lions

20 Puka Nacua, Rams @ Ravens

21 Deebo Samuel, 49ers vs. Seahawks

22 Jaylen Waddle, Dolphins vs. Titans

23 DeAndre Hopkins, Titans @ Dolphins

24 Amari Cooper, Browns vs. Jaguars

25 Calvin Ridley, Jaguars @ Browns

26 Zay Flowers, Ravens vs. Rams

27 Noah Brown, Texans @ Jets

28 Courtland Sutton, Broncos @ Chargers

29 Romeo Doubs, Packers @ Giants

30 Jakobi Meyers, Raiders vs. Vikings

31 Chris Godwin, Buccaneers @ Falcons

32 Rashee Rice, Chiefs vs. Bills

33 Tee Higgins, Bengals vs.
</item 17>

<item 18>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
get nothing generated and the drive ends in a three-and-out. Carr tried his first deep ball of the night, but it appeared Olave pulled up on the route,
increasing the frustration of the Saints QB.

10:42 p.m. — Once again, it's the Saints defense that comes through for New Orleans. The unit gets Lawrence to scramble twice, but the Jaguars can't come up
with a first down and are forced to punt. The only reason why the Saints are still in this game is because of Allen's defense.

Jaguars 24, Saints 16

10:38 p.m. — Touchdown! Hill, who got the Saints near the goal line, punches it in from a yard out, thanks to an excellent block from defensive lineman Khalen
Saunders. By far, the best drive of the night for New Orleans, and the offense converts on fourth down to six points.
</item 18>

<item 19>
Fantasy Football RB Rankings Week 14: Who to start, best sleepers at running back (Sporting News, 2023-12-07T22:07:00+00:00)
Titans

6 De'Von Achane, Dolphins vs. Titans

7 Breece Hall, Jets vs. Texans

8 Jahmyr Gibbs, Lions @ Bears

9 Alvin Kamara, Saints vs. Panthers

10 Saquon Barkley, Giants vs. Packers

11 Tony Pollard, Cowboys vs. Eagles

12 Bijan Robinson, Falcons vs. Buccaneers

13 Derrick Henry, Titans @ Dolphins

14 Kyren Williams, Rams @ Ravens

15 Josh Jacobs, Raiders vs. VIkings

16 Rachaad White, Buccaneers @ Falcons

17 Joe Mixon, Bengals vs. Colts

18 D'Andre Swift, Eagles @ Cowboys

19 Javonte Williams, Broncos @ Chargers

20 Kenneth Walker III, Seahawks @ 49ers

21 Jaylen Warren, Steelers vs. Patriots

22 Jerome Ford, Browns vs.
</item 19>

<item 20>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
8:55 p.m. — The Jaguars bring out a little razzle dazzle. Kirk takes a handoff, tosses it back to Lawrence and the QB finds Agnew for nine yards.

End of the first quarter: Jaguars 7, Saints 3

8:52 p.m. — Lawrence connects with Kirk for nine yards on third-and-three, and that's how the first quarter ends.

Jaguars 7, Saints 3

8:47 p.m. — Field goal! Grupe knocks down the 23-yard chip shot, and New Orleans is on the board with 1:26 left in the first quarter.

8:46 p.m. — Despite the excellent field position, the Saints cannot convert six yards out and instead have to settle for three points.

8:44 p.m. — A Kamara completion goes for seven yards, and the Saints have first-and-goal at the Jaguars six-yard line.

8:40 p.m. — Fumble!
</item 20>

<item 21>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
Only Joshua Dobbs, who ran for 55 yards, has scored double-digit Fantasy points against the Niners (18 points). Not that the Cowboys have been tested much --
Daniel Jones, Zach Wilson and the Patriots QBs are the other guys they've man-handled.

O-LINE: San Francisco has allowed a pass rush pressure on 36.4% of their snaps, which sounds like a lot but it's just a shade worse than league average. That
number is weighted by the Giants' decision to blitz on 84.6% of Purdy's dropbacks in Week 2, creating an inflated pass rush pressure rate. Despite the Giants'
efforts, Purdy still threw for 310 yards and two touchdowns in a game he didn't have Brandon Aiyuk in.

COWBOYS: Have become one of the most aggressive defenses in the league, ranking third from the bottom in zone coverage snaps.
</item 21>

<item 22>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
Revisiting the NBA caricature back in time, the New York Knicks became the first all-Black team in 1979. But their fans made their disapproval very apparent.
“It wasn’t so much New York attitudes, but fans around the league let you know how they felt about you as an opponent and as a Black man as well,” Knicks star
Earl Monroe told Newsday.

USA Today via Reuters May 15, 2021; San Antonio, Texas, USA; Phoenix Suns forward Torrey Craig (12) and San Antonio Spurs forward Keldon Johnson (3) fight for
loose ball as Suns guards Devin Booker (1) and Chris Paul (3) look on in the third quarterat AT&T Center. Mandatory Credit: Scott Wachter-USA TODAY Sports

We could list out all the scandals, fights, and controversies here, but you get the idea.
</item 22>

<item 23>
Chiefs vs. Packers live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-12-03T23:00:04+00:00)
Should've been a pass interference. It wasn't, though. And now, Kansas City could be on the brink of losing.

11:22 p.m.: Whole lot of laundry left back on the field. Looked like Rashee Rice may have fumbled the rock while scampering down the field. However, he was
ruled down with contact. At which point Pacheco threw a punch at Nixon, prompting an ejection. Nice...

11:18 p.m.: Referees make a baffling unnecessary roughness call on Jonathan Owens, gifting the Chiefs an extra 20 yards. That could prove vital.

11:14 p.m.: FIELD GOAL! And it's good! Right down the middle! What a kick by Carlson. Packers lead grows back to eight.

Packers 27, Chiefs 19

11:12 p.m.
</item 23>

<item 24>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
It was Paulson Adebo that punched the ball out. New Orleans gets the ball right back at their own 41-yard line.

8:33 p.m. — Missed field goal! Grupe pushes his attempt to the right, and the Saints come up with nothing on their opening drive. The rookie has now missed
three of his last five kicks.

8:33 p.m. — Jacksonville blitzes on third-and-seven and the pressure forces Carr to throw the ball away. New Orleans will have to settle for a 51-yard field
goal attempt by rookie Blake Grupe.

8:29 p.m. — Carr uses his legs to pick up another first down and get across midfield. The Saints QB certainly isn't known for scrambling, but he gets the job
done by rolling out to his right and rushing for a gain of 10 yards.

8:28 p.m.
</item 24>

<item 25>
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
</item 25>

<item 26>
Canada vs Jamaica live score, updates, highlights, result from CONCACAF Nations League quarterfinal second leg (Sporting News, 2023-11-21T22:35:30+00:00)
Antonio was replaced by Salernitana striker Trivante Stewart, but he struggled and was himself withdrawn in the 81st minute. Demarai Gray could step in, but he
himself is struggling for fitness, and while he remains with the team he was not part of the first leg matchday squad. Another option is Colorado Switchbacks
forward Romario Williams, who scored 15 goals in 29 USL Championship matches this season.

Other injuries for Jamaica to contend with include Cory Burke and Amari'i Bell, who both miss out on this international window.

Jamaica projected starting lineup (4-3-3): Blake (GK) — Leigh, Bernard, Pinnock, Lembikisa — Latibeaudiere, D. Johnson, Bailey — Reid, Nicholson, R. Williams.
</item 26>

<item 27>
Gio Reyna looks good in start for USMNT vs. Germany, but those involved in the finish are punished in 3-1 defeat (Sporting News, 2023-10-14T23:41:07+00:00)
Sergino Dest allowed the ball to deflect off his foot and into dangerous territory at the top of the box, de la Torre became a spectator with a too-great view
and central defender Chris Richards missed two opportunities to shut down the threat. McKennie, central defender Tim Ream and right back Joe Scally all bore
some responsibility for the second.

“When you watch the goals back — I had the opportunity to do that in the coaches’ office — it’s really these fine moments, these split seconds where you need to
be well-positioned, not open up any gaps in your back line,” Berhalter said. “And that’s where it went wrong.”

With the attempt to transform Musah into some semblance of Adams, though, it almost was certain to go wrong. The USMNT conjured a more compelling attack because
of Reyna’s presence, but the ability to control the game went missing.
</item 27>

<item 28>
Fantasy Football RB Rankings Week 12: Who to start, best sleepers at running back (Sporting News, 2023-11-21T21:33:00+00:00)
Chiefs

10 Breece Hall, Jets vs. Dolphins

11 Rhamondre Stevenson, Patriots @ Giants

12 Alvin Kamara, Saints @ Falcons

13 Isiah Pacheco, Chiefs @ Raiders

14 Brian Robinson Jr., Commanders @ Cowboys

15 Bijan Robinson, Falcons vs. Saints

16 Jonathan Taylor, Colts vs. Buccaneers

17 James Conner, Cardinals vs. Rams

18 D'Andre Swift, Eagles vs. Bills

19 Joe Mixon, Bengals vs. Steelers

20 Derrick Henry, Titans vs. Panthers

21 Rachaad White, Buccaneers @ Colts

22 Kyren Williams, Rams @ Cardinals

23 Alexander Mattison, Vikings vs. Bears

24 Gus Edwards, Ravens @ Chargers

25 Zach Charbonnet, Seahawks vs. 49ers

26 Javonte Williams, Broncos vs.
</item 28>

<item 29>
USA vs Germany player ratings: USMNT defensive errors blight positive performance by Pulisic, Weah (Sporting News, 2023-10-14T22:46:31+00:00)
The Sporting News reviews how each USMNT player performed across the 90 minutes.

MORE: Recap the 3-1 defeat for the USMNT against Germany in Hartford

USA player ratings vs Germany

USA starting lineup (4-3-3, right to left): 1. Turner (GK) — 19. Scally, 4. Richards (Carter-Vickers, 66'), 13. Ream, 2. Dest — 7. Reyna (de la Torre, 46'), 6.
Musah, 8. McKennie (Cardoso, 75') — 21. Weah (Aaronson, 66'), 20. Balogun (Pepi, 66'), 10. Pulisic (Paredes, 75').
</item 29>

<item 30>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
8:28 p.m. — The Saints narrowly avoid a three-and-out on their opening drive, as Derek Carr finds Alvin Kamara for a gain of five yards on third-and-4.

Jaguars 7, Saints 0

8:23 p.m. — Touchdown! Etienne Jr. barrels in from two yards out, and just like that, the Jaguars are on the board. Lawrence and Co. made it look easy against a
Saints defense who had not given up an opening drive TD since last season. Brandon McManus' extra point is good, and it's a seven-point lead just 5:16 into the
game for Jacksonville.
</item 30>

<item 31>
What USMNT can expect from Julian Nagelsmann, Germany in first match for new manager (Sporting News, 2023-10-06T20:56:33+00:00)
German national team squad for USA, Mexico friendlies

Pos Player Club Caps Goals GK Oliver Baumann Hoffenheim 0 0 GK Bernd Leno Fulham (ENG) 9 0 GK Marc-Andre ter Stegen Barcelona (SPA) 36 0 GK Kevin Trapp
Eintracht Frankfurt 7 0 DEF Robin Gosens Union Berlin 18 2 DEF Mats Hummels Borussia Dortmund 76 5 DEF David Raum RB Leipzig 18 0 DEF Antonio Rudiger Real
Madrid 62 2 DEF Niklas Sule Borussia Dortmund 47 1 DEF Jonathan Tah Bayer Leverkusen 17 0 DEF Malick Thiaw AC Milan (ITA) 2 0 MID Robert Andrich Bayer
Leverkusen 0 0 MID Julian Brandt Borussia Dortmund 44 3 MID Chris Fuhrich VfB Stuttgart 0 0 MID Leon Goretzka Bayern Munich 53 14 MID Pascal Gross Brighton
(ENG) 2 0 MID Ilkay Gundogan Barcelona
</item 31>

<item 32>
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
</item 32>

<item 33>
Patriots vs. Broncos live score, updates, highlights from NFL Sunday night football game (Sporting News, 2023-12-24T23:00:03+00:00)
Pregame: The Patriots OL in warmups appeared to be LT Vederian Lowe, LG James Ferentz, C David Andrews, RG: Sidy Sow and RT Mike Onwenu.

Pregame: Broncos inactives include TE Nate Adkins, OLB Nik Bonitto, QB Ben DiNucci, C Alex Forsyth, DE Elijah Garcia, OLB Thomas Incoom, S JL Skinner.

Pregame: The Patriots inactive include special teams captain Matthew Slater (hamstring) is inactive tonight, DT Sam Roberts, third QB/emergency Nathan Rourke,
WR JuJu Smith-Schuster (ankle), RB Rhamondre Stevenson (ankle), safety Jabrill Peppers (hamstring) and Hunter Henry (knee).

Pregame: Nathan Rourke impresses in the pregame with some one-handed grabs.

Nathan Rourke and Mac Jones: One-handed grabs in warmups.
</item 33>

<item 34>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
A MASSIVE stop for the Saints defense on 4th and inches 😱#JAXvsNO on Prime Video

Also available on #NFLPlus https://t.co/89nUeCngbn pic.twitter.com/hkRxyrs29q — NFL (@NFL) October 20, 2023

10:53 p.m. — Etienne Jr. gets three straight runs, but on third down, he is tackled inches short of a first down. Pederson is electing to keep the offense out
there.

10:50 p.m. — The Saints can't catch a break. The defense stops the Jaguars on third down, but Paulson Adebo is called for pass interference, giving Jacksonville
the automatic first down. The pass looked high, so Adebo felt it was uncatchable, but the officials disagree.

10:47 p.m. — After a promising last drive, Carr and Co. get nothing generated and the drive ends in a three-and-out.
</item 34>

<item 35>
Fantasy Football WR PPR Rankings Week 13: Who to start, best sleepers at wide receiver (Sporting News, 2023-11-29T20:27:00+00:00)
Falcons

13 Calvin Ridley, Jaguars vs. Bengals

14 Cooper Kupp, Rams vs. Browns

15 DeVonta Smith, Eagles vs. 49ers

16 DK Metcalf, Seahawks @ Cowboys

17 Chris Olave, Saints vs. Lions

18 Deebo Samuel, 49ers @ Eagles

19 DeAndre Hopkins, Titans vs. Colts

20 Courtland Sutton, Broncos @ Texans

21 Christian Kirk, Jaguars vs. Bengals

22 Terry McLaurin, Commanders vs. Dolphins

23 Nico Collins, Texans vs. Broncos

24 Rashee Rice, Chiefs @ Packers

25 Puka Nacua, Rams vs. Browns

26 Chris Godwin, Buccaneers vs. Panthers

27 Marquise Brown, Cardinals @ Steelers

28 Christian Watson, Packers vs. Chiefs

29 Adam Thielen, Panthers @ Buccaneers

30 Romeo Doubs, Packers vs.
</item 35>

<item 36>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
From Colin Kaepernick taking a knee during the national anthem to protest against racism, to domestic violence by players, to the Deflategate and Bountygate
scandals. But there have been bigger crises as well. The Union of Concerned Scientists accused the NFL of trying to intimidate scientists studying the link
between CTE and pro football. The NFL is already way past other leagues in terms of revenue, and now with the pivotal shift in its strategy, “America’s favorite
pastime” is on its way to world domination.

ADVERTISEMENT Article continues below this ad

Editorial Disclaimer: The views expressed are those of the author and do not necessarily reflect the views of EssentiallySports.

Watch This Story: Will Patrick Mahomes Eclipse Tom Brady as the NFL Goat? Travis Kelce Responds
</item 36>

<item 37>
Fantasy Football RB PPR Rankings Week 14: Who to start, best sleepers at running back (Sporting News, 2023-12-07T22:09:00+00:00)
Lions

36 Clyde Edwards-Helaire, Chiefs @ Bills

37 Kareem Hunt, Browns vs. Jaguars

38 Tyler Allgeier, Falcons vs. Buccaneers

39 Chuba Hubbard, Panthers @ Saints

40 Devin Singletary, Texans @ Jets

41 D'Onta Foreman, Bears vs. Lions

42 Chase Brown, Bengals vs. Colts

43 D'Ernest Johnson, Jaguars @ Browns

44 Jaleel McLaughlin, Broncos @ Chargers

45 Miles Sanders, Panthers @ Saints

46 Zach Charbonnet, Seahawks @ 49ers

47 Dalvin Cook, Jets vs. Texans

48 Joshua Kelley, Chargers vs. Broncos

49 Royce Freeman, Rams @ Ravens

50 Jeff Wilson Jr., Dolphins vs. Titans

51 Ty Chandler, Vikings @ Raiders

52 Latavius Murray, Bills @ Chiefs

53 Cordarrelle Patterson, Falcons vs.
</item 37>

<item 38>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
That included in the second half when he saw one target and couldn't catch it. He definitely wasn't shadowed by anyone and was almost never double-teamed,
though there were a couple of routes where a safety was in proximity. It could have had more to do with the Texans attacking the middle of the field against the
Falcons' zone coverage.

SAINTS: Have played the fifth-fewest snaps of zone coverage this season and have ignored tendencies some quarterbacks have had through the early portion of the
season. It's just what they like to do. Stud cornerback Marshon Lattimore has not followed receivers much this season, playing 87% of his snaps at right
cornerback (to the left of the quarterback). Their other primary outside corner, Paulson Adebo, has allowed a 50% catch rate on the season with minimal YAC.
</item 38>

<item 39>
Fantasy Football RB Rankings Week 14: Who to start, best sleepers at running back (Sporting News, 2023-12-07T22:07:00+00:00)
Patriots

22 Jerome Ford, Browns vs. Jaguars

23 Alexander Mattison, Vikings @ Raiders

24 Najee Harris, Steelers vs. Patriots

25 Ezekiel Elliott, Patriots @ Steelers

26 Gus Edwards, Ravens vs. Rams

27 James Cook, Bills @ Chiefs

28 Zack Moss, Colts @ Bengals

29 Keaton Mitchell, Ravens vs. Rams

30 AJ Dillon, Packers @ Giants

31 Dameon Pierce, Texans @ Jets

32 Aaron Jones, Packers @ Giants

33 Clyde Edwards-Helaire, Chiefs vs. BIlls

34 Jerick McKinnon, Chiefs vs. Bills

35 Roschon Johnson, Bears vs. Lions

36 Tyjae Spears, Titans @ Dolphins

37 Kareem Hunt, Browns vs. Jaguars

38 Tyler Allgeier, Falcons vs. Buccaneers

39 Chuba Hubbard, Panthers @ Saints

40 D'Onta Foreman, Bears vs.
</item 39>

<item 40>
Fantasy Football RB Rankings Week 14: Who to start, best sleepers at running back (Sporting News, 2023-12-07T22:07:00+00:00)
We also don't love Jerome Ford or Kareem Hunt (vs. Jaguars), as Jacksonville entered Week 12 allowing just 12.3 standard fantasy points per game to RBs (third
lowest in the NFL).

We say it almost every week, but the song remains the same: don't start Carolina backs Chuba Hubbard or Miles Sanders (@ Saints). It's even worse than usual
this week, as New Orleans has a pretty hard-hitting front-seven and the Bayou is no place for below-average offenses.

What are the biggest RB injuries in Week 14?

Two-time rushing champ Derrick Henry (head) suffered a huge blow to the head and neck area in Tennessee's Week 13 loss to the Colts, so don't be surprised if
the king gives up his throne to Tyjae Spears this week. He immediately left the game and proceeded to the locker room following the hit, and it was confirmed
that he would not return with a head injury.
</item 40>

<item 41>
Jets vs. Raiders live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-12T23:30:03+00:00)
Appeared to be in the fencing response while on the ground.

9:02 p.m.: Another big Jets play overturned by a penalty. Hall appeared to have the first down for 11 yards, but Laken Tomlinson is flagged for holding. Jets
will face a second-and-19.

First quarter

8:58 p.m.: Hall picks up a yard to bring the quarter to an end.

8:56 p.m.: O'Connell goes from nearly losing a fumble to throwing an interception right at Jordan Whitehead, who returns the pick out to the Raiders' 26.
Raiders are challenging the interception, but since all turnovers are reviewed, their timeout is used.

8:55 p.m.: Near-disaster to start the drive for the Raiders, as O'Connell muffs the snap under center. He falls on the ball to limit it to just a one-yard loss.

8:54 p.m.: Raiders will start from their own 25 after a touchback.
</item 41>

<item 42>
2023 NFL Week 11 injury roundup: Rams WR Cooper Kupp, Seahawks RB Kenneth Walker III among stars to exit (CBSSports.com, 2023-11-19T23:51:49+00:00)
Smith did return, however, for the final drive of the game in the losing effort. Head coach Pete Carroll said that Smith will "make it back." When asked if that
means for Thursday's matchup against San Francisco, the coach said, "I would think so."

Sam Howell (Commanders) received medical attention on the sidelines after enduring several hard hits to the upper body on a touchdown run against the Giants. He
was quickly cleared of a potential concussion, however, and remained in the game. Veteran journeyman Jacoby Brissett is Washington's backup.

RB

Aaron Jones (Packers) suited up against the Chargers despite a lingering hamstring issue, only to manage just five carries before suffering a knee injury. The
former Pro Bowler needed help to leave the field and was then carted to the locker room, replaced by A.J. Dillon.
</item 42>

<item 43>
Fantasy Football RB Rankings Week 12: Who to start, best sleepers at running back (Sporting News, 2023-11-21T21:33:00+00:00)
The Pats have surrendered 116 scrimmage yards per game and nine total TDs to RBs this season, so we like Barkley to pick up where he left off this Sunday (drive
up that free-agency value, 'Quon!).

You don't see running mates cracking the top five very often, but we had to make the exception for David Montgomery and Jahmyr Gibbs (vs. Packers). Entering
Week 11, Green Bay had surrendered nearly 140 all-purpose yards per game to RBs. Between Detroit's o-line, the Lions' high-flying offensive attack, and the
ruthless 1-2 punch DMont and Gibbs have been this season, the feast could be on very early for Dan Campbell's guys.

Take a collective sigh of relief, Tony Pollard (vs. Commanders) owners! TP looked solid against Carolina last week, averaging 5.1 yards per carry and finally
getting into the end zone for the first time since Week 1.
</item 43>

<item 44>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
9:15 p.m. — Olave is the target again on third down, but Carr's pass attempt is broken up by Tre Herndon. The Saints have to punt the ball away as the second
quarter reaches the halfway point, with 7:17 left in the half.

9:12 p.m. — On the first offensive play of the drive, Carr dumps it off to Kamara, who runs for a gain of 21 yards.

9:10 p.m. — The New Orleans defense comes up with a big stop, forcing the Jaguars to a three-and-out. The Saints get the ball back unscathed after failing on
the fourth down attempt.

9:05 p.m. — The Saints cannot convert on fourth down, as Carr's pass attempt to Chris Olave is tipped away from the receiver. The Jaguars get the bal at their
own 44.

9:05 p.m.
</item 44>

<item 45>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
O-LINE: It's possible that injuries that go as far back as to Week 2 along with some declining play from Tyler Biadasz and Terence Steele could be contributing
factors for Prescott's low ADOT. He doesn't want to get hit, so he's getting the ball out as fast as he can. Even against the 49ers he sped up his motion and
overshot those targets. He's just not as comfortable and the offense isn't adjusting well enough.

CHARGERS: Traditionally play a good amount of zone coverage but have changed it up more often this season and used more man-to-man, including versus Miami in
Week 1. But despite some headliners in the front seven and 16 sacks in their past three games, the Chargers rank fourth-worst in pass rush pressure rate at
29.5% this season. They also blitz at about the league average rate.
</item 45>

<item 46>
Fantasy Football QB Rankings Week 14: Who to start, best sleepers at quarterback (Sporting News, 2023-12-07T22:06:00+00:00)
Broncos

12 Russell Wilson, Broncos @ Chargers

13 Justin Fields, Bears vs. Lions

14 Gardner Minshew, Colts @ Bengals

15 Matthew Stafford, Rams @ Ravens

16 Trevor Lawrence, Jaguars @ Browns

17 Geno Smith, Seahawks @ 49ers

18 Derek Carr, Saints vs. Panthers

19 Joe Flacco, Browns @ Jaguars

20 Baker Mayfield, Buccaneers @ Falcons

21 Josh Dobbs, Vikings @ Raiders

22 Jake Browning, Bengals vs. Colts

23 Bryce Young, Panthers @ Saints

24 Aidan O'Connell, Raiders vs. Vikings

25 Desmond Ridder, Falcons vs. Buccaneers

26 Will Levis, Titans @ Dolphins

27 Bailey Zappe, Patriots @ Steelers

28 Mitch Trubisky, Steelers @ Patriots

29 Tommy DeVito, Giants vs. Packers

30 Zach Wilson, Jets vs. Texans
</item 46>

<item 47>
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
</item 47>

<item 48>
NFL roundup: Pats hit new low as Lions reach 9-3 for first time since 1962 (The Guardian, 2023-12-03T22:11:26+00:00)
Perhaps all that braggadocio paid off for the 49ers. Hard feelings spilled into the game, highlighted by a scrap in the third quarter that got 49ers linebacker
Dre Greenlaw and the the Eagles’ chief security officer tossed.

Dom DiSandro, a constant presence on the Eagles’ sideline, pulled Greenlaw off Smith after a reception. Greenlaw popped up and reached over two officials to
touch DiSandro’s face with a closed fist. Greenlaw was ejected. DiSandro, a cult hero in Philly for his ever-present backup when Eagles are out in public, also
was told to leave and walked to the locker room to a roaring ovation.

Los Angeles Chargers 6-0 New England Patriots

Justin Herbert threw for 212 yards and set up a pair of Cameron Dicker field goals that were all the Los Angeles Chargers (5-7) needed for their first shutout
in six years.
</item 48>

<item 49>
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
</item 49>

<item 50>
Breaking down each VAR intervention from wild first half of Tottenham vs Chelsea officiated by Michael Oliver (Sporting News, 2023-11-06T22:06:19+00:00)
By rule, any contact by the ball with the arm or hand of an attacking player is an automatic foul, regardless of arm position, intent, or any other factor.
Thus, the goal was disallowed.

Correct decision to rule out Sterling's goal? pic.twitter.com/VKnrNC0Y0K — Football Tweet ⚽ (@Football__Tweet) November 6, 2023

Cristian Romero sent off on VAR review, Chelsea awarded penalty

In what was easily the defining moment of the match, Chelsea were ultimately awarded a penalty after a wild passage of play in the 31st minute where they
initially put the ball in the back of the net. The goal was ruled out, but a penalty was eventually given along with the first red card.

The ball pinged around the Tottenham penalty area wildly with Spurs unable to clear after blocking multiple efforts, until Moises Caicedo finally buried a
long-distance effort with a low finish inside the left post.
</item 50>

<item 51>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
After looking dead in the water, the Saints have come alive.

10:56 p.m. — Carr connects with Thomas on the first play of the drive for a gain of 17. He follows that up by finding Hill at the 18-yard line for the 19-yard
reception.

10:54 p.m. — Turnover on downs! Lawrence gives it to Etienne Jr. on a read option, but the Saints wrap up by the running back before he can get the first down.
Stop me if you've heard me say this — the Saints' defense is the sole reason this is remains a close game. This time, the unit sets up Carr and the offense at
their own 47-yard line with 7:29 left.
</item 51>

<item 52>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
Grupe doinks the extra point off the uprights and in to make it 24-16 with 14:21 left.

With DT Khalen Saunders lead blocking, Taysom Hill walks into the end zone 🙌#JAXvsNO on Prime Video

Also available on #NFLPlus https://t.co/89nUeCngbn pic.twitter.com/dsN6wkMGKb — NFL (@NFL) October 20, 2023

10:37 p.m. — The Saints toss it to Kamara, but he's chased down by the Evan Lloyd before getting over the end zone. New Orleans has to go for it on fourth down
from a yard out.

End of the third quarter: Jaguars 24, Saints 9

10:33 p.m. — Kamara is denied twice from two yards out, and that's how the third quarter ends.
</item 52>

<item 53>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
Jones then rushes for three yards.

7:45 p.m.: Austin Jones picks up just five on the first-down carry, but on the second-down play, Notre Dame's Benjamin Morris is called for defensive holding on
a pass attempt, giving USC the first down up to the 34.

7:44 p.m.: Zachariah Branch returns the kickoff out to the USC 19.

7:39 p.m. Notre Dame scoring play: The Fighting Irish are on the board first. Sam Hartman drops back and fires a pass to a leaping Gi'Bran Payne, who
back-pedals into the end zone for the 4-yard touchdown. Notre Dame 7, USC 0

7:39 p.m.: Back-to-back runs by Audric Estime pick up eight yards to set up a third-and-2.

7:37 p.m.
</item 53>

<item 54>
Fantasy Football WR PPR Rankings Week 13: Who to start, best sleepers at wide receiver (Sporting News, 2023-11-29T20:27:00+00:00)
Jaguars

49 Robert Woods, Texans vs. Broncos

50 Jonathan Mingo, Panthers @ Buccaneers

51 Jameson Williams, Lions @ Saints

52 Zay Jones, Jaguars vs. Bengals

53 Tutu Atwell, Rams vs. Browns

54 Greg Dortch, Cardinals @ Steelers

55 Jalen Guyton, Chargers @ Patriots

56 Lynn Bowden Jr., Saints vs. Lions

57 Quentin Johnston, Chargers @ Patriots

58 Justin Watson, Chiefs @ Packers

59 Treylon Burks, Titans vs. Colts

60 Josh Reynolds, Lions @ Saints

61 Keith Kirkwood, Saints vs. Lions

62 Cedric Tillman, Browns @ Rams

63 Trey Palmer, Buccaneers vs. Panthers

64 A.T. Perry, Saints vs. Lions

65 Michael Gallup, Cowboys vs. Seahawks

66 JuJu Smith-Schuster, Patriots vs.
</item 54>

<item 55>
VAR apology list in Premier League: Updated list of PGMOL apologies for referee mistakes in English football (Sporting News, 2023-09-30T21:27:02+00:00)
Referees once again took the headlines on the opening matchday of the 2023/24 Premier League season following an incorrect VAR decision in Manchester United's
fixture against Wolves.

Gary O'Neil's side were denied a late penalty after a foul from Andre Onana on Sasa Kalajdzic. Despite a long VAR check, Wolves were not given the spot-kick in
injury time and lost the match 1-0.

Fans watching the game were in disbelief when the call was made, and similar incidents have happened since, including against United. Bruno Fernandes said he
would wait for an apology — one that never arrived — after Cristian Romero was not punished for handball in the Red Devils' 2-0 loss to Tottenham, and plenty of
onlookers debated the penalty won by Marcus Rashford in United's subsequent comeback win at home to Nottingham Forest.
</item 55>

<item 56>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
There's nothing to suggest Moss is struggling, which means his playing time doesn't figure to dwindle.

THIS WEEK: Colts coach Shane Steichen said he's ramping up Taylor's workload in practice, and the official team website believes Taylor's snap share will
increase both this week and as the season goes on. But Moss still figures to be the lead back and handle a majority of high-value touches.

JAGUARS: Last week's showing against a Bills run defense that was disinterested in running the ball helped push their run defense numbers to new heights. On the
season they've given up one touchdown on the ground, 3.6 yards per carry, a 6.0% explosive run rate and 2.27 yards after contact per rush to running backs. Only
the explosive run rate doesn't register among the top-six across the league.
</item 56>

<item 57>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
A statement opening drive from Jacksonville ends in an Etienne TD @swaggy_t1#JAXvsNO on Prime Video

Also available on #NFLPlus https://t.co/89nUeCngbn pic.twitter.com/Y0k3aMHhha — NFL (@NFL) October 20, 2023

8:22 p.m. — The speedy Jamal Agnew takes a reverse and races down to the Saints two-yard line. The Jaguars are threatening early.

The flip to Jamal Agnew gets the @Jaguars down to the 2.#JAXvsNO on Prime Video

Also available on #NFLPlus https://t.co/89nUeCngbn pic.twitter.com/AeSr88NtkK — NFL (@NFL) October 20, 2023

8:21 p.m. — The Jaguars keep the drive alive, as Lawrence finds Christian Kirk for 10 yards, picking up the fourth first down of the drive.
</item 57>

<item 58>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
His career-long run is 13 yards. This past preseason Ingram did rock for 4.4 yards per run but no carry went more than 11 yards. His 2022 preseason wasn't
better than his 2023 preseason.

THIRD DOWNS: Demercado has worked as the Cardinals third-down guy since Week 2, playing 74% of those snaps. He's also had some reps in their two-minute offense.
It's not a stretch to say he's been Arizona's passing downs RB. That should remain as part of his role moving forward. But honestly, unless Ingram gets a hot
hand early, Demercado should be given a chance to work running downs too.

RAMS: Have taken a step forward as a decent run defense. In their past three games, they're holding running backs to 3.6 yards per carry and are better than
league average in yards before and after contact as well as in missed tackles.
</item 58>

<item 59>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
As he scrambled to his right on third down, he appeared to reach for his groin after throwing the incomplete pass. He stayed down for a bit, spoke to the
training staff, and eventually walked his way to the sidelines.

11:03 p.m. — The Jaguars pick up a first down, but are stopped on three straight plays and will have to punt. I mentioned this earlier, Jacksonville let New
Orleans hang around and now are paying for it. The Saints have the ball with 4:30 to go.

Jaguars 24, Saints 24

10:57 p.m. — Touchdown! Bang-bang-TD. Carr tosses one for Thomas at the back of the end zone, and the receiver is able to stay inbounds for the score. New
Orleans wasted no time at all getting down field and in the end zone. The Saints go for two, and Carr lofts one to a wide open Kamara to tie the game.
</item 59>

<item 60>
Breaking down each VAR intervention from wild first half of Tottenham vs Chelsea officiated by Michael Oliver (Sporting News, 2023-11-06T22:06:19+00:00)
Chelsea have a THIRD goal disallowed as Sterling is offside 🤯 pic.twitter.com/brMes6qQQ7 — Mail Sport (@MailSport) November 6, 2023

Reece James avoids red card despite elbow to Destiny Udogie

While two Tottenham defenders escaped an early shower earlier in the match for incidents that could have potentially seen them off, Chelsea also had a player
avoid further punishment just before halftime.

Reece James caught Destiny Udogie in the face with a trailing elbow while challenging for a bouncing ball in the air. Referees have been strict with incidents
such as these, and it was surprising to see James get away with just a yellow card.

The incident was indeed reviewed, but the VAR official did not ultimately advise a check for Michael Oliver.
</item 60>

<item 61>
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
</item 61>

<item 62>
Chiefs vs. Packers live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-12-03T23:00:04+00:00)
For 59 minutes, the story of Week 13's 'Sunday Night Football' clash was Jordan Love. The first-year starter continued to showcase his evolution as a big-game
player, dicing up Kansas City's All-World defense with incredible efficiency.

Then came the blown calls.

The Packers edged past the Chiefs on Sunday, beneficiaries of another Love masterpiece — an increasingly common sight in the 2023 season. But it was the game's
final moments that drew the most intrigue, mostly because of their incredulous nature.

Jonathan Owens was whistled for an unnecessary roughness that never was on the game's final drive, penalized for crashing into a scrambling Patrick Mahomes on
the field of play. Soon after, Marquez Valdes-Scantling was seemingly impeded by Green Bay cornerback Carrington Valentine on a streak play, an unabashed pass
interference call in most circumstances. The umpires fell silent.
</item 62>

<item 63>
Fantasy Football RB PPR Rankings Week 14: Who to start, best sleepers at running back (Sporting News, 2023-12-07T22:09:00+00:00)
Fantasy RB PPR Rankings Week 14: Who to start, sit at running back

Rankings based on full-point PPR scoring formats

Rank Player

1 Christian McCaffrey, 49ers vs. Seahawks

2 Austin Ekeler, Chargers vs. Broncos

3 Travis Etienne, Jaguars @ Browns

4 De'Von Achane, Dolphins vs. Titans

5 Raheem Mostert, Dolphins vs. Titans

6 Jahmyr Gibbs, Lions @ Bears

7 Alvin Kamara, Saints vs. Panthers

8 Saquon Barkley, Giants vs. Packers

9 David Montgomery, Lions @ Bears

10 Breece Hall, Jets vs. Texans

11 Bijan Robinson, Falcons vs. Buccaneers

12 Josh Jacobs, Raiders vs. Vikings

13 Rachaad White, Buccaneers @ Falcons

14 Tony Pollard, Cowboys vs.
</item 63>

<item 64>
Fantasy Football RB Rankings Week 12: Who to start, best sleepers at running back (Sporting News, 2023-11-21T21:33:00+00:00)
Bears

43 Dameon Pierce, Texans vs. Jaguars

44 Royce Freeman, Rams @ Cardinals

45 Jeff Wilson Jr., Dolphins @ Jets

46 Rico Dowdle, Cowboys vs. Commanders

47 Antonio Gibson, Commanders @ Cowboys

48 Miles Sanders, Panthers @ Titans

49 Tyjae Spears, Titans vs. Panthers

50 Clyde Edwards-Helaire, Chiefs @ Raiders

51 Dalvin Cook, Jets vs. Dolphins

52 Zack Moss, Colts vs. Buccaneers

53 Kenneth Gainwell, Eagles vs. Bills

54 Tony Jones Jr., Cardinals vs. Rams

55 Elijah Mitchell, 49ers @ Seahawks

56 Jaleel McLaughlin, Broncos vs. Browns

57 Justice Hill, Ravens @ Chargers

58 Chase Edmonds, Buccaneers @ Colts

59 Boston Scott, Eagles vs.
</item 64>

<item 65>
Fantasy Football RB PPR Rankings Week 14: Who to start, best sleepers at running back (Sporting News, 2023-12-07T22:09:00+00:00)
Eagles

15 Kyren Williams, Rams @ Ravens

16 Joe Mixon, Bengals vs. Colts

17 Javonte Williams, Broncos @ Chargers

18 Derrick Henry, Titans @ Dolphins

19 D'Andre Swift, Eagles @ Cowboys

20 Jaylen Warren, Steelers vs. Patriots

21 Alexander Mattison, Vikings @ Raiders

22 Jerome Ford, Browns vs. Jaguars

23 Kenneth Walker III, Seahawks

24 Najee Harris, Steelers vs. Patriots

25 James Cook, Bills @ Chiefs

26 Zack Moss, Colts @ Bengals

27 Keaton Mitchell, Ravens vs. Rams

28 AJ Dillon, Packers @ Giants

29 Ezekiel Elliott, Patriots @ Steelers

30 Aaron Jones, Packers @ Giants

31 Jerick McKinnon, Chiefs @ Bills

32 Tyjae Spears, Titans @ Dolphins

33 Gus Edwards, Ravens vs. Rams

34 Dameon Pierce, Texans @ Jets

35 Roschon Johnson, Bears vs.
</item 65>

<item 66>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
The Saints have been held without a touchdown through the first three quarters, but are knocking on the door with third-and-one.

10:32 p.m. — Rayshawn Jenkins take a bad penalty in the end zone for the Jaguars, hitting Foster Moreau late on an incomplete pass. The Saints move up to just
two yards out.

10:31 p.m. — Taysom Hill gets the call on back-to-back plays for the Saints. Taking it himself each time, he picks up gains of one and five to move the chains.

10:26 p.m. — Allen continues to be aggressive on fourth down. After a Kamara catch comes up two yards short, he takes a handoff on fourth down and moves the
chains. New Orleans has the ball at the Jaguars' nine-yard line with just over two minutes to go in the quarter.

10:25 p.m.
</item 66>

<item 67>
Fantasy Injury Updates Week 10: News on Justin Jefferson, Ja'Marr Chase, T.J. Hockenson & Curtis Samuel (Sporting News, 2023-11-11T21:17:00+00:00)
In addition, K.J. Osborn (concussion) is also listed as "questionable," though his status steadily improved throughout the week from DNP on Wednesday to full
practice on Friday. If Jefferson is back, he's a must-start. If Jefferson is out but Osborn returns, both Osborn and Jordan Addison are worth using.

WEEK 10 PPR RANKINGS:

QBs | RBs | WRs | TEs | D/STs | Kickers

Is Ja'Marr Chase playing Week 10?

UPDATE: ESPN's Jeremy Fowler reported late Saturday that the Bengals are "hopeful" that Chase will play against Houston, but they won't know for sure until
after a pre-game workout.

UPDATE 2: Chase is officially ACTIVE.

Chase (back) appears ready to take his status down to kickoff. According to The Athletic's Dianna Russini, the Bengals' star receiver will work out on Sunday
morning and his status will be determined afterward.
</item 67>

<item 68>
USA vs Germany player ratings: USMNT defensive errors blight positive performance by Pulisic, Weah (Sporting News, 2023-10-14T22:46:31+00:00)
The Celtic defender had 22 touches and gave away possession just two times, completing two dribbles and making two clearances. Carter-Vickers was not a target
for Germany to attack nearly as much as the other three defenders on the pitch, a strong nod to his abilities.

65th min: Brenden Aaronson — 7

Probably the the U.S. substitute to make the biggest impact, Brenden Aaronson was bright in the attack, dazzling with his dribbling skills and helping usher the
U.S. forward amidst a second-half onslaught from Germany. A good showing from the Union Berlin winger who needs confidence at the moment.

65th min: Ricardo Pepi — 5

It wasn't an ideal situation for Ricardo Pepi to enter in, coming on with the U.S. shell-shocked from the quickfire Germany double. Still, he provided very
little up front, with just eight touches in 24 minutes of action.
</item 68>

<item 69>
Fantasy Football RB PPR Rankings Week 14: Who to start, best sleepers at running back (Sporting News, 2023-12-07T22:09:00+00:00)
Tampa Bay has a pretty good run defense, so Allgeier can't be trusted outside of a desperate flex play with his nine average touches over the past two weeks.

What are the biggest RB injuries in Week 14?

Derrick Henry (head/neck), Rhamondre Stevenson (ankle), Kenneth Walker III (oblique), Aaron Jones (knee), D'Onta Foreman (ankle), and D'Andre Swift
(undisclosed) are all "questionable," at best, to suit up this week. We know for sure Stevenson will be out, but we'll have to monitor the injury reports
throughout the week for the rest.

Jonathan Taylor (thumb) underwent surgery last week and will miss the next few weeks, opening the door for Zack Moss to resume his role as Indy's super-sub lead
back.

We'll be updating these RB PPR rankings all week, so check back for the latest player movement.
</item 69>

<item 70>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
The two-minute warning hits with the Saints having the ball at the Jaguars' 41-yard line.

Jaguars 31, Saints 24

11:12 p.m. — Touchdown! Kirk sends the SuperDome into silence, as he takes a short-yard pass from Lawrence and weaves through the Saints defense for a 44-yard
touchdown. Jacksonville finally cracks through a New Orleans defense that had its number in the second half to retake the lead with 3:08 to go.

Christian Kirk is fast and the Jaguars have the lead 💯#JAXvsNO on Prime Video

Also available on #NFLPlus https://t.co/89nUeCngbn pic.twitter.com/SQfWTMpTUg — NFL (@NFL) October 20, 2023

11:06 p.m. — Just like that, the Saints are forced to punt after three plays, but the concern is Carr.
</item 70>

<item 71>
Fantasy Football RB PPR Rankings Week 14: Who to start, best sleepers at running back (Sporting News, 2023-12-07T22:09:00+00:00)
Buccaneers

54 Justice Hill, Ravens vs. Rams

55 Rico Dowdle, Cowboys vs. Eagles

56 Kenneth Gainwell, Eagles @ Cowboys

57 Khalil Herbert, Bears vs. Lions

58 Tank Bigsby, Jaguars @ Browns

59 Samaje Perine, Broncos @ Chargers

60 Chase Edmonds, Buccaneers @ Falcons

61 Boston Scott, Eagles @ Cowboys

62 Matt Breida, Giants vs. Packers

63 Jamaal Williams, Saints vs. Panthers
</item 71>

<item 72>
Man United vs Chelsea final score, result and highlights as Scott McTominay brace gives Ten Hag vital win (Sporting News, 2023-12-06T23:27:00+00:00)
Man United subs (12): To be confirmed

Ben Chilwell remains unavailable for Chelsea and Malo Gusto has been missing with a knee injury, but fellow defender Reece James is available again after
suspension, as is Marc Cucurella.

Romeo Lavia and Christopher Nkunku are likely to still be sidelined and Conor Gallagher is banned after receiving two yellow cards against Brighton. Carney
Chukwuemeka, Trevoh Chalobah and Wesley Fofana are out.

Chelsea lineup (4-3-3, right to left): Sanchez (GK) — Disasi, Silva, Colwill, Cucurella — Sterling, Fernandez, Caicedo — Mudryk, Palmer, Jackson.
</item 72>

<item 73>
Canada vs Jamaica live score, updates, highlights, result from CONCACAF Nations League quarterfinal second leg (Sporting News, 2023-11-21T22:35:30+00:00)
local (7:30 p.m ET / 4:30 p.m. PT)

Location: BMO Field (Toronto, Canada)

Referee: Cesar Ramos (MEX)

Starting lineups:

Canada (4-4-2): Borjan - Laryea, Miller, Cornelius, Johnston (Millar 84') - Davies, Eustaquio (Russell-Rowe 89'), Kone (Kaye 74'), Buchanan (Hoilett 74') -
Larin (Osorio 74'), David

Jamaica (4-2-3-1): Blake - Leigh (Gray 94'), Pinnock, Lowe, Lembikisa - Johnson, Latibeaudiere (Hector 46') - Bailey (Bernard 90'), Nicholson, De Cordova-Reid -
Gray

It looked like it was going to be a comfortable night for Canada when Davies opened the scoring on 25 minutes after a lung-bursting run.
</item 73>

<item 74>
Chiefs vs. Packers live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-12-03T23:00:04+00:00)
Romeo Doubs got much more than the 16 yards needed for the first down



📺: #KCvsGB on NBC

📱: Stream on #NFLPlus https://t.co/CQH1cx3gZS pic.twitter.com/BKmoRsoe7R — NFL (@NFL) December 4, 2023

10:43 p.m.: For the first time today, the ball is punted following a three-and-out. Green Bay defense held firm on that one. Love has a chance to add to the
Packers' lead.

10:39 p.m.: For the first time in ages, the Packers fail to conjure up any magic on offense. Chiefs finally get the ball. back with a chance to take the lead.

10:28 p.m.: TOUCHDOWN! Mahomes finds Noah Gray with a peel route to bring the Packers' lead back down to two. Your move, Mr. Love.

Noah Gray wide open in the end zone from 2 yards out
</item 74>

<item 75>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
Overall the targets have favored Mostert only because he had more of them in Week 3 against Denver (7 to 4).

GIANTS: Are about to get run over. Their 4.3-yard rushing average they've allowed is a shade worse than league average but they rate poorly in rushing
touchdowns allowed (five), rushes of 10-plus yards allowed (14) and missed tackles on runs (24, fourth-worst in football).

DOLPHINS: Have split the workload pretty evenly despite the snap shares morphing in Achane's favor. Last week Achane had 11 touches to Mostert's 10. The week
before Achane had 22 to Mostert's 20. The week before that ... Achane wasn't a thing and Mostert had 19 touches to Salvon Ahmed's six (Achane had none).
</item 75>

<item 76>
Fantasy Football WR PPR Rankings Week 14: Who to start, best sleepers at wide receiver (Sporting News, 2023-12-07T22:11:00+00:00)
Colts

50 Odell Beckham Jr., Ravens vs. Rams

51 Jonathan Mingo, Panthers @ Saints

52 Jameson Williams, Lions @ Bears

53 Xavier Gipson, Jets vs. Texans

54 Jalen Guyton, Chargers vs. Broncos

55 Darius Slayton, Giants vs. Packers

56 Quentin Johnston, Chargers vs. Broncos

57 Trey Palmer, Buccaneers @ Falcons

58 K.J. Osborn, Vikings @ Raiders

59 JuJu Smith-Schuster, Patriots @ Steelers

60 DJ Chark, Panthers @ Saints

61 Wan'Dale Robinson, Giants vs. Packers

62 Khalil Shakir, Bills @ Chiefs

63 Alec Pierce, Colts @ Bengals

64 Justin Watson, Chiefs vs.
</item 76>

<item 77>
Fantasy Football WR PPR Rankings Week 14: Who to start, best sleepers at wide receiver (Sporting News, 2023-12-07T22:11:00+00:00)
Bills

33 Tee Higgins, Bengals vs. Colts

34 Jerry Jeudy, Broncos @ Chargers

35 Brandin Cooks, Cowboys vs. Eagles

36 Diontae Johnson, Steelers vs. Patriots

37 Elijah Moore, Browns vs. Jaguars

38 Adam Thielen, Panthers @ Saints

39 Tyler Lockett, Seahawks @ 49ers

40 Josh Downs, Colts @ Bengals

41 George Pickens, Steelers vs. Patriots

42 Jaxon Smith-Njigba, Seahawks @ 49ers

43 Drake London, Falcons vs. Buccaneers

44 Zay Jones, Jaguars @ Browns

45 Jordan Addison, Vikings @ Raiders

46 Jayden Reed, Packers @ Giants

47 Robert Woods, Texans @ Jets

48 Gabe Davis, Bills @ Chiefs

49 Tyler Boyd, Bengals vs. Colts

50 Odell Beckham Jr., Ravens vs.
</item 77>

<item 78>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
8:40 p.m. — Fumble! Tevaughn Campbell runs into Agnew on the punt, forcing the Jaguars returner to muff the ball and the Saints recover yet again. Back-to-back
breaks for New Orleans, who takes over possession deep into Jacksonville territory with 3:36 left in the first quarter.

Jamal Agnew was ready to receive the punt but his own teammate came in and just completely took him out.



Some messy football.pic.twitter.com/UxavIZXbZf — Ari Meirov (@MySportsUpdate) October 20, 2023

8:40 p.m. — The Saints can't take advantage of the fumble, as the Jaguars force a three-and-out.

8:37 p.m. — Fumble! On the Jaguars first offensive play after the missed Saints field goal, Kirk loses control of the ball after securing a catch and the Saints
come up with the recovery. It was Paulson Adebo that punched the ball out.
</item 78>

<item 79>
Breaking down each VAR intervention from wild first half of Tottenham vs Chelsea officiated by Michael Oliver (Sporting News, 2023-11-06T22:06:19+00:00)
This passage of play was not reviewed by VAR. It's unclear exactly why, but an assumption can be made that the VAR official was likely not aware of the incident
until play had already restarted, at which point he cannot intervene. Those incidents have to be caught before play restarts, which is extremely difficult to do
as the game continues to flow.

🚨| Romero intentionally kicks Colwill but VAR have not checked it. pic.twitter.com/VCfMjmYEWR — CentreGoals. (@centregoals) November 6, 2023

Raheem Sterling goal disallowed

Chelsea were the next to see a goal chalked off, as Raheem Sterling's 21st minute equaliser was nullified on review. The decision came as Sterling's initial
effort, blocked by Pedro Porro, deflected straight back onto the arm of the Chelsea forward.
</item 79>

<item 80>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
With it being fourth down, McManus comes out for a field goal.

9:38 p.m. — Interception! Marcus Lattimore comes up with a massive play for the Saints, picking off Lawrence down inside the 10-yard line with just 34 seconds
to go in the half. Lawrence was looking for Agnew, but Lattimore dove in front of the receiver for the pick. The officials are going to review to see if
Lattimore maintained possession, otherwise it may be an incomplete pass.

9:36 p.m. — Fake punt! Not so fast! Pederson dips into bag of tricks and calls for the fake punt. Logan Cooke connects with Tim Jones for a 17-yard gain, and
the Jaguars keep possession. That took some stones on Pederson's part, but it pays off, giving Lawrence and the offense a chance to find the end zone before the
end of the half.

9:35 p.m.
</item 80>

<item 81>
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
</item 81>

<item 82>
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
</item 82>

<item 83>
Prisco's Week 12 NFL picks: Jaguars beat Texans in AFC South battle, Saints get key divisional win vs. Falcons (CBSSports.com, 2023-11-23T21:30:38+00:00)
Check it out if you want to know which side to bet for every game in Week 12.

Sunday, 1 p.m. ET (CBS, Paramount+)

The Bucs are playing a second straight road game, while the Colts are coming off a bye. That's a big edge for the Colts. Even so, I think the Bucs have the
better team and Baker Mayfield will play well in this one. Gardner Minshew will not. Bucs win it, although they are banged up some on defense.

Pick: Bucs 30, Colts 21

New England Patriots (-3) at New York Giants

Sunday, 1 p.m. ET (Fox, fubo)

These are two of the bottom teams in the league, both with quarterback issues. Tommy DeVito did play well for the Giants last week, but Bill Belichick has had
great success against rookie quarterbacks.
</item 83>

<item 84>
Breaking down each VAR intervention from wild first half of Tottenham vs Chelsea officiated by Michael Oliver (Sporting News, 2023-11-06T22:06:19+00:00)
Chelsea were given a penalty and Tottenham went down to 10 men. #TOTCHE pic.twitter.com/sOzTrxgBzm — NBC Sports Soccer (@NBCSportsSoccer) November 6, 2023

Watch in UK:

"AMID FRENZY AND FURY!" 🤯



Cole Palmer levels for Chelsea as Cristian Romero sees red! 🟥 pic.twitter.com/1oULwk1uOP — Sky Sports Premier League (@SkySportsPL) November 6, 2023

Nicolas Jackson goal disallowed for offside

Chelsea would see a third goal of the half disallowed as Nicolas Jackson put the ball in the net on 37 minutes but Raheem Sterling was offside in the buildup
just past the midfield stripe. There's very little argument to be had here, and the game played on.

While it was a decision that featured little, if any, controversy, it added to the mayhem of the half and contributed to the game's overall narrative.
</item 84>

<item 85>
Fantasy Football RB Rankings Week 12: Who to start, best sleepers at running back (Sporting News, 2023-11-21T21:33:00+00:00)
We'll be updating these standard RB rankings all week, so check back for the latest player movement.

Fantasy RB Rankings Week 12: Who to start, sit at running back

Rankings based on standard, non-PPR scoring

Rank Player

1 Christian McCaffrey, 49ers @ Seahawks

2 Austin Ekeler, Chargers vs. Ravens

3 Saquon Barkley, Giants vs. Patriots

4 David Montgomery, Lions vs. Packers

5 Jahmyr Gibbs, Lions vs. Packers

6 Tony Pollard, Cowboys vs. Commanders

7 Raheem Mostert, Dolphins @ Jets

8 Travis Etienne, Jaguars @ Texans

9 Josh Jacobs, Raiders vs. Chiefs

10 Breece Hall, Jets vs.
</item 85>

<item 86>
Breaking down each VAR intervention from wild first half of Tottenham vs Chelsea officiated by Michael Oliver (Sporting News, 2023-11-06T22:06:19+00:00)
📸 - The official VAR image, offside! No 2-0! pic.twitter.com/Md6DIzmAVe — 𝐀𝐅𝐂 𝐀𝐉𝐀𝐗 💎 (@TheEuropeanLad) November 6, 2023

Destiny Udogie escapes red card for bad tackle

Tottenham were lucky to remain with 11 players in the 18th minute, as Destiny Udogie went in with a horrible two-footed tackle on Raheem Sterling out wide.

Udogie would see yellow initially from Michael Oliver, but there was a subsequent VAR check to review for a possible red card, and for good reason. Udogie's
tackle was extremely dangerous, as he lunged in with a leg-breaker.

Ultimately, the Tottenham defender would escape without further punishment for one reason: he missed.
</item 86>

<item 87>
Tottenham’s Unbeaten Run Ends With 4-1 Home Loss to Chelsea (Sport Grill, 2023-11-06T22:18:35+00:00)
Sterling meanwhile scored for Chelsea amidst that incident seconds later but his goal was ruled out for handball, after his first shot rebounded off Porro onto
his right arm before he put the ball away beyond Vicario.

Sterling though had found himself the subject of a reckless tackle from Udogie two minutes earlier, with the Italian getting away with a yellow card.

Fernandez and Thiago Silva then saw shots go wide for Chelsea but tensions soon hit boiling point in the 28th minute, as Moises Caicedo had an equalising goal
disallowd due to Jackson interfering with play as the Colombian delivered his shot upon goal.

Romero meanwhile clipped Fernandez inside the box with a high-footed challenge which sent his compatriot to ground, and resulted in a red card for the Spus
defender following a lengthy VAR review and referee – Michael Oliver awarded Chelsea a penalty.
</item 87>

<item 88>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
11:21 p.m. — Oh, so close for Moreau. On third-and-goal, the tight end is left wide open in the back left corner, Carr finds him, but it goes off Moreau's
fingertips and incomplete. It'll be fourth down for the Saints with 25 seconds left.

11:19 p.m. — After an Olave catch picks up eight, Kamara rushes for four to get the Saints to the six-yard line. There's under a minute left in regulation with
the Saints down seven.

11:17 p.m. — Kamara has been excellent tonight for the Saints, in both the passing and running game. He takes a handoff for 18 yards, giving New Orleans a first
down at the Jacksonville 18-yard line.

11:12 p.m. — Carr hits Hill for 18 yards, then tosses two dump offs to Kamara for gains of nine and seven.
</item 88>

<item 89>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
The October 1 matchup between the Chiefs and the Jets drew 27 million viewers. And became the most-watched Sunday TV show since the last Super Bowl! And the
last Super Bowl had an actual concert by Rihanna.

Revealed: The Dark Side Of Pat McAfee & Why Rob Gronkowski Is In The Firing Line

Kaepernick, who? Deflategate, what? In the media frenzy surrounding the two lovebirds, other issues get thrown out of the window. How can fans forget that the
NFL is also organizing games outside the American borders with a view to garnering international appeal? The NFL has scheduled 5 games abroad this season. It is
also addressing the concussion controversies. It recently added both new concussion rules and a new $100 million initiative called “Play Smart, Play Safe,” to
make the sport safer for players. And all the effort is showing.
</item 89>

<item 90>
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
</item 90>

<item 91>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
He also ducked under an end-zone target instead of leaping for it. It's worth noting that a 36-yard crosser he ran against the Chargers flies in the face of
this as he separated from man coverage with speed and technique, then turned upfield and ran outside before racing past a defender and diving for the pylon.

OSBORN: Has a 50% catch rate on the year and that includes whether he faces zone coverage or man coverage. He sees more targets per route run against man
coverage and averages more yards per catch and yards after catch against man coverage. Over his career, targets do seem to come more frequently against man
coverage and he has been more explosive with them.

BEARS: Play zone coverage at the fourth-highest rate of any defense this season (79.2%). And because Cousins is much more explosive of a passer against man
coverage, expect Chicago to keep up their zone defense.
</item 91>

<item 92>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
I'd rather start both Colts RBs, Javonte Williams and Chuba Hubbard if Miles Sanders is out.

LAST WEEK: After James Conner left with an injury, Demercado played 100% of the Cardinals snaps. They could have used veteran RB Corey Clement to help him out
but kept him on special-teams duty. And Demercado actually played fairly well, flashing solid speed and physicality on his runs with some patience blended in.
He's not as big as Conner but he played kind of like him.

THIS WEEK: Arizona released a depth chart with second-year back Keaontay Ingram as the first stringer. It is expected that Ingram will work with Demercado in
the Cardinals backfield this week.

INGRAM: Through 15 regular-season games over two years, Ingram has averaged 1.9 rush yards per carry. His career-long run is 13 yards.
</item 92>

<item 93>
Raiders vs. Lions live score, updates, highlights from NFL 'Monday Night Football' game (Sporting News, 2023-10-30T22:20:03+00:00)
The throw was a bit low, but Adams still had it in his grasp for a second. Las Vegas will punt.

10:16 p.m. — It was hard to find a conclusive angle of what happened there, but Lions fans are making it known they think Reynolds was down. It doesn't matter.
It's Raiders ball with a chance for Las Vegas to take the lead.

10:13 p.m. FUMBLE — For now, the Raiders force a fumble by Reynolds and instantly end the Lions' drive. Maxx Crosby ripped it right out of his arms. Was he
down? That's what officials are taking a closer look at.

10:11 p.m. — Another first down by Gibbs, who has 116 scrimmage yards, and the Lions have 1st & Goal.

10:09 p.m. — Officials come out to measure whether Craig Reynolds got a first down...and he did.
</item 93>

<item 94>
USA vs Germany player ratings: USMNT defensive errors blight positive performance by Pulisic, Weah (Sporting News, 2023-10-14T22:46:31+00:00)
Matt Turner says no ❌



Watch USA vs. Germany live on TNT or Max 📺 pic.twitter.com/x2HslCk3s2 — B/R Football (@brfootball) October 14, 2023

RB: Joe Scally — 6

Joe Scally was tidy in possession, and while he offered very little in the attack, that was largely by design as they didn't need him on that right side with
Tim Weah cooking.

Scally defended ok, and wasn't guilty of any big mistakes, which is more than most of the other U.S. defenders can say. It wasn't a standout performance by any
means, and the whole back line has some soul searching to do, but others were far more culpable than the Borussia Monchengladbach man.
</item 94>

<item 95>
Ten Hag responds to Carra: Man Utd have actually improved (Sky Sports, 2023-10-28T21:30:00+00:00)
"In high ball regains, we are a top of the Premier League. In the middle [of the pitch] ball regains, we are top. The pressing is very good. So that's not the
truth, what he [Carragher] is telling."

Please use Chrome browser for a more accessible video player FREE TO WATCH: Highlights from Sheffield United’s Premier League clash with Manchester United

In a fortnight where United have picked up three straight wins against Brentford, Sheffield United and FC Copenhagen, albeit via far from convincing
performances, Christian Eriksen said United still need to find their "balance and routines" this season.

Asked about those comments, Ten Hag said: "We are in the right direction. We have a way to go. I see positives but I see negatives.

"What Christian is referring to is we are not consistently in possession on the level where we can be. Like Arsenal away, the first 30 minutes in Bayern Munich
away. We should do this on a consistent basis.
</item 95>

<item 96>
Fantasy Football RB Rankings Week 14: Who to start, best sleepers at running back (Sporting News, 2023-12-07T22:07:00+00:00)
The injury highlights the importance of handcuffs, as Zack Moss has put up multiple top-10 performances with and without Taylor this season.

Seattle's Kenneth Walker III (oblique) missed Week 12 and 13, and we're not confident in his ability to suit up against the hard-hitting 49ers coming off a big
win in Philly. Backup Zach Charbonnet exited early because of a knee injury against the Cowboys, putting his status in doubt, too. If both are out, DeeJay
Dallas would start and lead the backfield in touches.

Green Bay's Aaron Jones has a sprained MCL, and sources have revealed that the Packers continue to consider him week-to-week. He only logged four carries before
sustaining the injury in Week 11, then he sat for the Packers' Thanksgiving Day tilt with the Lions and their Sunday Night Football win over Kansas City. Why
rush him back if Green Bay is already winning games?
</item 96>

<item 97>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
He tries to find Evans up the middle, but Christian Roland-Wallace swats the ball out of Evans' hands to force the three-and-out.

8:31 p.m.: This time, Jones is halted almost as soon as he picked up the handoff from Williams, getting brought down by JD Bertrand for a loss of four and
giving the Fighting Irish the ball at their own 33.

8:31 p.m.: Jones is stopped a yard short on the third-down run, and the Trojans again face a fourth-and-1. The offense stays out on the field.

8:30 p.m.: Branch shows off his explosiveness, blazing ahead for 17 yards to set up a much more manageable third-and-3 at the Fighting Irish 31.

8:28 p.m.: Following an incompletion, Williams appeared to score a 38-yard rushing touchdown to tie the game at 10.
</item 97>

<item 98>
Fantasy Football WR PPR Rankings Week 13: Who to start, best sleepers at wide receiver (Sporting News, 2023-11-29T20:27:00+00:00)
Chiefs

31 Diontae Johnson, Steelers vs. Cardinals

32 Tee Higgins, Bengals @ Jaguars

33 George Pickens, Steelers vs. Cardinals

34 Jerry Jeudy, Broncos @ Texans

35 Tyler Lockett, Seahawks @ Cowboys

36 Drake London, Falcons @ Jets

37 Noah Brown, Texans vs. Broncos

38 Josh Downs, Colts @ Titans

39 Brandin Cooks, Cowboys vs. Seahawks

40 DeVante Parker, Patriots vs. Chargers

41 Jahan Dotson, Commanders vs. Dolphins

42 Jayden Reed, Packers vs. Chiefs

43 Amari Cooper, Browns @ Rams

44 Jaxon Smith-Njigba, Seahawks @ Cowboys

45 Curtis Samuel, Commanders vs. Dolphins

46 Elijah Moore, Browns @ Rams

47 Rondale Moore, Cardinals @ Steelers

48 Tyler Boyd, Bengals vs. Jaguars

49 Robert Woods, Texans vs.
</item 98>

<item 99>
Fantasy Football RB Rankings Week 14: Who to start, best sleepers at running back (Sporting News, 2023-12-07T22:07:00+00:00)
It wouldn't make much sense for a four-win team to rush back its franchise player.

Patriots dual-purpose back Rhamondre Stevenson (ankle) suffered an injury on a nasty hip-drop tackle in New England's Week 13 loss to the Chargers. Bill
Belichick and company already noted that 'Mondre would miss multiple weeks, so we're bumping Ezekiel Elliott way up against the Steelers.

D'Andre Swift took a hard hit and exited Philadelphia's game late against the 49ers, but it's tough to know if he's actually hurt or was just kept out because
of the lopsided score. If Swift can't go in Week 14 against Dallas, Kenneth Gainwell and Boston Scott will split touches, with Gainwell likely garnering flex
value.

Jonathan Taylor underwent thumb surgery last week and is expected to miss a few weeks. Tough for Taylor owners to ride the home stretch of the regular season
without JT, but at least they could get him back for the end of the fantasy playoffs.
</item 99>

<item 100>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
Foye Oluokun makes a house call off the deflection ‼️ #JAXvsNO on Prime Video

Also available on #NFLPlus https://t.co/89nUeCngbn pic.twitter.com/6dwZB25nxD — NFL (@NFL) October 20, 2023

10:12 p.m. — An interesting play call for the Jaguars on third down just now. Needing six yards at their own 29, the call from the sidelines is a draw, and
Etienne Jr. comes up less than a yard short of a first down. Pederson elects not to go for it, and the Jaguars will punt away. Jacksonville is playing a
dangerous game, letting New Orleans stick around.

Jaguars 17, Saints 9

10:06 p.m. — Field goal! Grupes improves to three of four on the night, booting a 42-yarder.
</item 100>
=== END ITEM id=a8d1bc3eead136b7 ===
