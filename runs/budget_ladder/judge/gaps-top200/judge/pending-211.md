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

=== ITEM id=11fc21ee1744fb4a ===
Gold sentences and facts:
Sentence 0: Likely with the sole intent of keeping Messi fit in that time off, and the added bonus of raking in significant cash, Inter Miami scheduled a two-match tour of China in early November after their regular season concluded.
  Fact 0.0: Inter Miami scheduled a two-match tour of China in early November.
  Fact 0.1: The China tour was scheduled after Inter Miami's regular season concluded.
  Fact 0.2: The likely sole intent of the China tour was keeping Messi fit during that time off.
  Fact 0.3: The China tour had the added bonus of raking in significant cash.
Sentence 1: Eventually, Alvaro Barreal’s 78th-minute goal ended any hope that Inter Miami had to complete a stunning playoff charge, and the defeat coupled with CF Montreal’s big 4-1 victory over Portland means Inter Miami are officially out of the postseason running.
  Fact 1.0: Alvaro Barreal scored a goal in the 78th minute.
  Fact 1.1: Barreal's 78th-minute goal ended any hope Inter Miami had of completing a stunning playoff charge.
  Fact 1.2: Inter Miami's defeat, together with CF Montreal's 4-1 victory over Portland, means Inter Miami are officially out of the postseason running.
Sentence 2: Lionel Messi's arrival at Inter Miami has brought with it a craze for fans to get a glimpse of one of the sport's most talented and legendary players of all time.
  Fact 2.0: Lionel Messi's arrival at Inter Miami has brought a craze for fans to get a glimpse of him.
  Fact 2.1: Lionel Messi is one of the sport's most talented players of all time.
  Fact 2.2: Lionel Messi is one of the sport's most legendary players of all time.

Retrieved items:
<item 1>
MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (Sporting News, 2023-12-03T23:24:00+00:00)
The winter meetings end on Thursday.

Yoshinobu Yamamoto meeting with Yankees, already met with Mets

Date: Wednesday, Dec. 6

Source: Jon Morosi, MLB Network and Will Sammon, The Athletic

The Yankees could be on the verge of adding Soto, but they might not be done. The Yankees are reportedly going to meet with Yoshinobu Yamamoto in New York, the
top pitcher on the market, on Monday. MLB Network's Jon Morosi reported New York is considered to be one of the top teams to sign him, along with the Red Sox,
Giants, Dodgers and Cubs.

That will be the second time Yamamoto has met with a New York team. He reportedly already met with Mets owner Steve Cohen in Japan last week.

'Decent chance' Corbin Burnes is traded this winter

Date: Wednesday, Dec.
</item 1>

<item 2>
Champions League permutations, scenarios: What teams need to qualify from groups for 2023/24 Round of 16 stage (Sporting News, 2023-12-12T21:28:00+00:00)
28 PSG 1-1 Newcastle Nov. 28 Milan 1-3 Dortmund Dec. 13 Dortmund 1-1 PSG Dec. 13 Newcastle 1-2 Milan

Group G

Team GP W D L GD P 1. Man City (Q) 6 6 0 0 +11 18 2. RB Leipzig (Q) 6 4 0 2 +3 12 3. Young Boys 6 1 1 4 -6 4 4. Red Star Belgrade 6 0 1 5 -8 1

Manchester City and RB Leipzig confirmed their knockout places after four games played and City's 3-2 comeback win over the Bundesliga team on November 28
clinched top spot in Group G for Pep Guardiola. Young Boys drop into the Europa League.

Results

Date Fixture/Result Sept. 19 Young Boys 1-3 RB Leipzig Sept.
</item 2>

<item 3>
What USMNT can expect from Julian Nagelsmann, Germany in first match for new manager (Sporting News, 2023-10-06T20:56:33+00:00)
There are no natural right-backs on the roster, meaning he will either have to pidgeonhole a center-back (Antonio Rudiger or Niklas Sule) out wide, sacrifice
Josh Kimmich's presence in midfield to move him back, or move Pascal Gross back. None of those are ideal options.

Whether Nagelsmann deploys a 4-2-3-1 or a 3-2-4-1, the tactical approach will likely remain the same.

Getting the best out of young superstar Jamal Musiala will be one of the most important aspects of Nagelsmann's tenure, as Musiala has blossomed into a
world-class talent at Bayern Munich, but the 20-year-old has just one goal in 23 international caps to this point.

Nagelsmann will also look to introduce a few overlooked players, starting with Robert Andrich who could factor into the midfield setup as a traditional No. 6,
especially as Ilkay Gundogan enters the twilight of his career.
</item 3>

<item 4>
MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (Sporting News, 2023-12-03T23:24:00+00:00)
Even though stud reliever Yennier Cano emerged as the top candidate to take the job, Kimbrel could bolster the back end of the O's bullpen.

Victor Caratini lands with Astros

Date: Tuesday, Dec. 5

Source: Chandler Rome, The Athletic and Mark Feinsand, MLB.com

Veteran catcher Victor Caratini is headed to Houston on a two-year deal worth $12 million. The 30-year-old will serve as the backup to new starter Yainer Diaz
now that Martin Maldonado has moved on.

Caratini filled a similar role in Milwaukee the last two years, slashing .259/.327/.383 with seven home runs in 62 games in 2023.

Pirates acquire Marco Gonzales from Braves

Date: Tuesday, Dec.
</item 4>

<item 5>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
MORE: Inter Miami season tickets for 2024 season see unprecedented jump in price

(Also, you'll notice a photo of Lionel Messi's jersey hanging in his locker in that tweet below, a pretty good indication that he'll return tonight)

Scene is set for Fan Appreciation Night 🏟️#MIAvCIN | 7:30 PM ET pic.twitter.com/9I07uq9hGW — Inter Miami CF (@InterMiamiCF) October 7, 2023

2 hours to kickoff: A report from well-connected Argentine journalist Gaston Edul last night indicated that Inter Miami are likely to have Lionel Messi back for
this match in some capacity. Edul reported that "the idea is for Leo Messi to get minutes when Inter Miami plays FC Cincinnati".

That makes it sound like Messi will only be available off the bench, but it's better than nothing to have a game-changer like him available at all.
</item 5>

<item 6>
Shohei Ohtani rumors tracker: Latest news, updates on free agent's MLB future (Sporting News, 2023-11-27T21:20:11+00:00)
That’s gotta be super disappointing for Mariners fans starved for a title, right?

On the other hand, maybe the M’s know all about Ohtani’s desire to keep the rumor mill quiet, and leaking “news” like this would please Ohtani and his camp.

‘Timing could be right for a Cubs-Ohtani union’

Date: Nov. 16

Source: Jesse Rogers, ESPN

The Cubs were one of the seven finalists for Ohtani the first time around, but lack of the DH in the NL at the time made it hard for Ohtani to choose Chicago.
His primary goal was showing he could both hit and pitch at a high level for an MLB team, and trying to play the outfield instead of just DHing would have been
too much, even for Ohtani.

Now, though? The NL has the DH, and the Cubs are itching to make a sport-shaking signing. Well, another sport-shaking signing.
</item 6>

<item 7>
Top 25 MLB offseason trade candidates (Yardbarker, 2023-11-13T23:16:32+00:00)
It was the first time he stayed healthy for a 162-game schedule. The result was a season that’ll get him down-ballot MVP support.

Robert is a prime-aged superstar and, unlike Soto or Burnes, he’s nowhere near free agency. He’ll make $12.5M next year, $15M in 2025 and is controllable via
$20M team options for 2026-27. Trading Robert would signify a complete teardown that the Sox probably don’t want. Yet the haul would be astronomical if they
decided to go in that direction.

25. Pete Alonso, 1B, Mets

Alonso was the subject of early offseason trade speculation. With the Mets projecting a less active offseason and placing a priority on 2025, it wasn’t out of
the question he could be available. Alonso is projected for a $22M arbitration salary and will be a free agent after next year.

New York has subsequently walked back some of their statements about a possible retool.
</item 7>

<item 8>
Inter Miami friendly matches for 2024 preseason: Lionel Messi to play Newell's Old Boys, China tour cancelled (Sporting News, 2023-11-30T21:41:00+00:00)
20, 2024 TBD (rumored) Inter Miami vs. River Plate AT&T Stadium

(Dallas, TX, USA)

Messi vs Ronaldo set as Inter Miami schedule Al Nassr friendly

Lionel Messi and Cristiano Ronaldo will meet in a club friendly between Inter Miami and Al Nassr in Riyadh, Saudi Arabia on Thursday, February 1 with kickoff at
1 p.m. ET (9 p.m. local time in Saudi Arabia).

The match comes as the second of a double-header for Inter Miami in Saudi Arabia as part of the annual Riyadh Season Cup showcase. Three days prior, Inter Miami
will also meet fellow Saudi club Al Hilal.

Messi and Ronaldo have squared off 35 times across their careers, with Messi winning 16 times to Ronaldo's 10, plus nine draws. Messi claimed the most recent
face-off as PSG won their friendly matchup 5-4 in Riyadh last time around.
</item 8>

<item 9>
MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (Sporting News, 2023-12-03T23:24:00+00:00)
He is sitting on 417 career saves, ranking eighth all-time. He has a chance to vault all the way up to fourth, with Francisco Rodriguez (fourth) at 437 and
Kenley Jansen (420 saves) the only other active reliever ahead of him.

Trent Grisham likely headed to New York in Soto deal

Date: Wednesday, Dec. 6

Source: Joel Sherman, New York Post

The Yankees won't just be getting one outfielder from the Padres; it appears they'll be getting two. The NY Post's Joel Sherman reported Trent Grisham would
also likely be on the move headed to New York. Grisham enjoyed a pair of breakout seasons to start his career in San Diego and has twice earned Gold Gloves
(2020 and 2022), but his offensive production has dwindled, with him batting under .200 in back-to-back seasons.

Juan Soto to Yankees 'close to being finalized'

Date: Wednesday, Dec.
</item 9>

<item 10>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
47th min: Luciano Acosta is fouled on the edge of the attacking third, and it gives FC Cincinnati a free-kick early in the second half. Alvaro Barreal's
delivery is floated way high in the air and falls to the far post, but after a nervy moment it's cleared.

Lionel Messi begins to warm up on the touchline, and he may be brought on soon to help Inter Miami save their postseason chances.

Kickoff: The second half is underway, and there are no changes from Inter Miami, which means Lionel Messi remains on the bench for now. With their playoff hopes
now squarely on the line, it's a huge call from Gerardo Martino not to bring Messi on now, and it could speak to how fit he truly is.

FC Cincinnati make one change, as Sergio Santos comes off, replaced by Aaron Boupendza up front.
</item 10>

<item 11>
Inter Miami friendly matches for 2024 preseason: Lionel Messi to play Newell's Old Boys, China tour cancelled (Sporting News, 2023-11-30T21:41:00+00:00)
Inter Miami no va a viajar a China. La gira que incluía dos amistosos se cae por temas burocráticos/comerciales. pic.twitter.com/8I0jBxg4Zz — Gastón Edul
(@gastonedul) October 30, 2023

Instead, Inter Miami met NYCFC in a hastily arranged friendly at DRV PNK Stadium on November 10 to honor Lionel Messi's most recent Ballon d'Or. The friendly is
being dubbed the "Noche d'Or" or "Night of Gold" as a nod to his latest achievement.
</item 11>

<item 12>
Chicago Fire vs Inter Miami live score, result, updates, highlights from Lionel Messi in MLS match (Sporting News, 2023-10-04T23:33:00+00:00)
Expect some attacking changes in the second half. #InterMiamiCF — Alex Windley (@aaw_1998) October 5, 2023

Around the rest of the league, the New York Red Bulls have picked up a massive three points off Eastern Conference leaders FC Cincinnati with a 2-1 win, while
CF Montreal grabbed a last-gasp equalizer against the Houston Dynamo, and Charlotte FC pummeled Toronto FC 3-0. Not exactly an ideal trio of results for others
chasing a playoff spot.

Chicago Fire vs. Inter Miami: First Half

42nd min: Sergio Busquets picks up the first yellow card of the match for what can only be described as a football tackle on Brian Gutierrez near the center
circle. Busquets has no argument there.

38th min: Chance, Chicago Fire! OFF THE INSIDE OF THE POST AND OUT! So close to an opener!
</item 12>

<item 13>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
@fccincinnati goalkeeper @roman_413 had nothing but praise for @LuchoAcosta94 and Pat Noonan 🟠🔵 pic.twitter.com/Xyp2ozr7n5 — CBS Sports Golazo ⚽️
(@CBSSportsGolazo) October 3, 2023

1 hour 15 mins to kick: Lionel Messi was nominated for not only MLS Newcomer of the Year for the 2023 season, but also 2023 MLS MVP.

Laughable doesn't even begin to describe that blatant PR move, considering that most of the damage Messi has done for Inter Miami has come in Cup competitions.
He has one goal and two assists in 247 minutes of play in actual MLS competition. Lionel Messi has been fun, but let's hope the league doesn't make a mockery of
itself by actually giving Messi either honor.
</item 13>

<item 14>
Top 25 MLB offseason trade candidates (Yardbarker, 2023-11-13T23:16:32+00:00)
While the offseason has gotten rolling, trade season hasn’t quite arrived. The Tigers acquired Mark Canha from Milwaukee in the biggest swap of the first couple
weeks. Otherwise, the GM Meetings simply served to set the stage for future transactions.

That’ll surely involve some notable trades. Unlike the summer deadline, projecting which players will change hands is difficult at this stage of the offseason.

Aside from the A’s, there aren’t any teams clearly in rebuild mode. Clubs like the Rockies, Royals, White Sox, Nationals and Angels have uphill paths to
contention, yet none has indicated they’re prepared to punt on the 2024 season entirely.

The Padres, Twins, Rays, Brewers and Guardians are all aiming to contend but have questions about their payroll. That’s standard operating procedure for Tampa
Bay, Milwaukee and Cleveland. San Diego and, to a lesser extent, Minnesota have shown a willingness to spend in recent years but are scaling back — in both
cases, likely tied to their uncertain local television rights contracts.
</item 14>

<item 15>
Chicago Fire vs Inter Miami live score, result, updates, highlights from Lionel Messi in MLS match (Sporting News, 2023-10-04T23:33:00+00:00)
We have the 🐐 in the building pic.twitter.com/aPt7b0waFq — Chicago Fire FC (@ChicagoFire) October 4, 2023

1 hour 30 mins to kick: A lot of teams have indicated that their preparation for Inter Miami varies wildly depending on whether Lionel Messi will play, but
Chicago Fire midfielder Xherdan Shaqiri played his own cards close to his chest when asked if they are waiting for news on Messi's availability.

"The preparation is not going to change, we're going to prepare as normal as always," Shaqiri said in his pre-match availability Monday. "Everybody is excited
to play against Inter Miami. If Messi is injured or not, personally I am not thinking too much about this. Of course Inter Miami is a different team when Messi
is playing or not playing, you see that in the last games when Messi is in the team they are better, but we prepare like normal for every game."
</item 15>

<item 16>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
1 hour 30 mins to kick: As if Inter Miami's predicament tonight wasn't difficult enough, requiring a victory to keep their playoff hopes alive, it will have to
come against the best team in Major League Soccer through the 2023 regular season.

FC Cincinnati won the Supporters' Shield as the regular season champion, confirmed on Wednesday despite suffering defeat. It's been an exceptional season for
the club, and they won't stop here just because they have nothing tangible left to gain over the final few matches.

Campeones!!! 🏆⚽️🏆 2023 supporters’ shield winners 🟠🔵 pic.twitter.com/96ckfHkKEp — Santiago Arias (@santiagoarias13) October 7, 2023

1 hour 45 mins to kick: It's Fan Appreciation Night at DRV PNK Stadium, where they're giving out Inter Miami bucket hats to the first few fans through the
gates.
</item 16>

<item 17>
Chicago Fire vs Inter Miami live score, result, updates, highlights from Lionel Messi in MLS match (Sporting News, 2023-10-04T23:33:00+00:00)
Tomas Aviles is suspended for yellow card accumulation, while Ian Fray and Corentin Jean are both out for the season with ACL injuries.

Inter Miami starting lineup (4-3-3): Callender (GK) — Yedlin, Kryvtsov, Miller, Allen — Arroyo, Busquets, Cremaschi — Farias, Martinez, Taylor.

Inter Miami subs (9): Dos Santos (GK), McVey, Sailor, Ulloa, J. Mota, D. Ruiz, Sunderland, Stefanelli.

How to watch Chicago Fire vs. Inter Miami

Date: Wednesday, Oct. 4, 2023

Wednesday, Oct. 4, 2023 Time: 8:30 p.m. ET / 5:30 p.m. PT

8:30 p.m. ET / 5:30 p.m.
</item 17>

<item 18>
MLB free agency tracker: Live updates on news, rumors, signings and trades after 2023 Winter Meetings (Sporting News, 2023-12-23T23:54:00+00:00)
And fans will have to wait a bit longer before hearing a final resolution on his decision. The Newark Star-Ledger's Bob Klapisch reported Yamamoto isn't
expected to make a decision until after Christmas, and that it could run until around Jan. 1-4.

Pirates re-sign franchise legend Andrew McCutchen

Date: Tuesday, Dec. 19

Source: Jason Mackey, Pittsburgh Post-Gazette

The Pirates have been making a few veteran free-agent signings to bolster the rotation. Now, they're bringing back a franchise icon. Pittsburgh has reportedly
inked Andrew McCutchen to a one-year, $5 million.

McCutchen enjoyed a solid return to Pittsburgh in 2023, slashing .256/.378/.397 with 12 home runs in 112 games. It was his first season in Pittsburgh since
2017.

Angels discussing Blake Snell

Date: Tuesday, Dec.
</item 18>

<item 19>
Inter Miami friendly matches for 2024 preseason: Lionel Messi to play Newell's Old Boys, China tour cancelled (Sporting News, 2023-11-30T21:41:00+00:00)
Spain's World Cup-winning midfielder spent five years with Vissel Kobe after spending his entire club career until that point with Barcelona, where he played
alongside Messi, Sergio Busquets and Jordi Alba during an era of astonishing success in Catalonia.

"Vissel Kobe is a powerhouse club in Asia coming off of a historic season after winning the J1 League, so we're thrilled about this opportunity to sharpen our
team in a match like this one. We continue to look for the best ways to prepare for 2024, and feel confident this match and this tour will help us do that,"
said Chief Soccer Officer and Sporting Director Chris Henderson.

Boyhood Messi club to face Inter Miami in USA

After their Asia trip, Inter Miami will host a friendly at DRV PNK Stadium against Newell's Old Boys.

The team from Argentina hold a special place in the heart of Messi and Martino.
</item 19>

<item 20>
MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (Sporting News, 2023-12-03T23:24:00+00:00)
Cubs losing optimism in signing Ohtani

Date: Tuesday, Dec. 5

Source: Bob Nightengale, USA Today

The Cubs have been viewed as one of Ohtani's likeliest destinations for a while. It appears that might no longer be the case. USA Today's Bob Nightengale
reported one high-ranking executive believes the Cubs' optimism of signing Ohtani "has now significantly wanted." The report stated that leaves the Dodgers,
Blue Jays, Angels and Giants as the remaining finalists.

Ohtani has 'positive feeling' about Blue Jays

Date: Tuesday, Dec. 5

Source: Jon Heyman, The New York Post

The Blue Jays reported met with Ohtani on Monday, but even before he went to talk with the team, Ohtani reportedly had a "positive feeling about Toronto," along
with other cities and teams, including the Dodgers. He has been linked to Toronto and Los Angeles throughout the process.
</item 20>

<item 21>
Argentina vs Paraguay live score, result, updates, highlights from CONMEBOL World Cup qualifying (Sporting News, 2023-10-12T23:22:00+00:00)
Had Inter Miami been still in the playoff hunt, with a potential postseason run on the horizon, Argentina might have played it a bit safer with Messi in this
international window. Yet now that his long offseason break is confirmed, Messi may be more aggressive with his minutes here knowing that, after Inter Miami's
final two meaningless regular-season matches, he will only have international breaks to keep him sharp until February.

According to a report earlier today, Messi will not start tonight, but is likely to play much or all of the second half, while Lautaro Martinez and Julian
Alvarez both start a national team match for the first time. World Cup hero Mario Kempes is a big fan of that.

"No deberíamos entrar en la polémica, como pasó con Batistuta y Crespo. Lautaro tuvo un bajón en el Mundial, entró Julián y cambió muchos las cosas, pero ahora
volvió a hacer goles. Y Julián es muy molesto.
</item 21>

<item 22>
Champions League permutations, scenarios: What teams need to qualify from groups for 2023/24 Round of 16 stage (Sporting News, 2023-12-12T21:28:00+00:00)
7 Atletico 6-0 Celtic Nov. 7 Lazio 1-0 Feyenoord Nov. 28 Lazio 2-0 Celtic Nov. 28 Feyenoord 1-3 Atletico Dec. 13 Atletico 2-0 Lazio Dec. 13 Celtic 2-1 Feyenoord

Group F

Team GP W D L GD P 1. Bor. Dortmund (Q) 6 3 2 1 +3 11 2. PSG (Q) 6 2 2 2 +1 8 3. AC Milan 6 2 2 2 -3 8 4. Newcastle 6 1 2 3 -1 5

Group F confirmed one qualifier ahead of the final round of matches with the impressive Borussia Dortmund sealing their place in the Round of 16.
</item 22>

<item 23>
Argentina vs Paraguay live score, result, updates, highlights from CONMEBOL World Cup qualifying (Sporting News, 2023-10-12T23:22:00+00:00)
Lionel Messi enters for Julian Alvarez, and takes the captain's armband from Nicolas Otamendi with a chuckle, as Otamendi puts it on Messi himself despite Messi
telling him not to give it up.

It's kind of odd that Lionel Scaloni would turn down the chance to bring Messi on at halftime without burning a substitution window, only to see him enter only
eight minutes later, but here we are.

EL REY A LA CANCHA 🔟✅



Lionel Messi ingresó por Julián Álvarez a los 52 minutos en Argentina vs. Paraguay.



¿Marcará algún gol? pic.twitter.com/Fj7Dqcsfps — TNT Sports Argentina (@TNTSportsAR) October 13, 2023

50th min: Antonio Bareiro picks up a hilarious yellow card after a coming together with Cristiano Romero.
</item 23>

<item 24>
MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (Sporting News, 2023-12-03T23:24:00+00:00)
NY Post's Jon Heyman reported Miami is at least believed to be listening to trade packages for its young starters, including Jesus Luzardo, Braxton Garrett and
Edward Cabrera, among others.

Alex Verdugo 'expected' to stay with Yankees despite potential Juan Soto trade

Date: Wednesday, Dec. 6

Source: Jon Morosi, MLB Network

The Yankees acquired Alex Verdugo yesterday from the Red Sox. With the team's reported interest in Juan Soto, there was some speculation that Verdugo could be
flipped to the Padres, however, MLB Network's Jon Morosi reported that New York is "expected" to keep the outfielder rather than include him in a deal with San
Diego.

Juan Soto trade to Yankees 'is likely'

Date: Wednesday, Dec. 6

Source: Jack Curry, YES and Brandon Tierney, WFAN

New York landed Alex Verdugo last night in a deal with the Red Sox.
</item 24>

<item 25>
Inter Miami season tickets: Lionel Messi demand causes 2024 prices soar to most expensive in world (Sporting News, 2023-10-04T22:12:56+00:00)
Meanwhile, another nearby rival, Atlanta United, will feature its cheapest season ticket for $605 in 2024, or just $525 for founding members.

Inter Miami season-ticket glitch causes scare

Already, price increases have Inter Miami season ticket holders on edge, but a computer glitch saw supporters fed an even bigger scare.

Mike Ryan, a Miami local who regularly appears on the radio program The Dan LeBatard Show, posted on social media his shock when he received a 2024 renewal for
$30,600 for his two seats, which in 2023 cost just $6,802. Ryan then posted a follow-up a few hours later that stated he was contacted by Inter Miami
representatives who indicated that pricing was incorrect thanks to a computer glitch that sent supporters quotes for additional seats they did not actually
have.
</item 25>

<item 26>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
Álvaro Barreal off the rebound to give @fccincinnati the lead late against Inter Miami. pic.twitter.com/DpZEQ2O01H — Major League Soccer (@MLS) October 8, 2023

76th min: Two more changes for Inter Miami, as Josef Martinez is curiously withdrawn, replaced by Nick Stefanelli. Robert Taylor also enters for DeAndre Yedlin.
They have to win to stay alive in the MLS playoff race.

67th min: Chance, FC Cincinnati! ANOTHER BONKERS SAVE BY DRAKE CALLENDER! HE'S UNBEATABLE TONIGHT! Aaron Boupendza crosses to Brandon Vazquez on the counter,
and while the latter is clean through on goal, Callender comes across his goal to make a sensational stop!

The flag goes up, meaning it won't count as a save, but the replay looked incredibly close, so Callender's stop means that VAR does not have a chance to
intervene.
</item 26>

<item 27>
Champions League permutations, scenarios: What teams need to qualify from groups for 2023/24 Round of 16 stage (Sporting News, 2023-12-12T21:28:00+00:00)
19 Young Boys 1-3 RB Leipzig Sept. 19 Man City 3-1 Red Star Belgrade Oct. 4 RB Leipzig 1-3 Man City Oct. 4 Red Star Belgrade 2-2 Young Boys Oct. 25 RB Leipzig
3-1 Red Star Belgrade Oct. 25 Young Boys 1-3 Man City Nov. 7 Man City 3-0 Young Boys Nov. 7 Red Star Belgrade 1-2 RB Leipzig Nov. 28 Man City 3-2 RB Leipzig
Nov. 28 Young Boys 2-0 Red Star Belgrade Dec. 13 RB Leipzig 2-1 Young Boys Dec. 13 Red Star Belgrade 2-3 Man City

Group H

Team GP W D L GD P 1. Barcelona (Q) 6 4 0 2 +6 12 2.
</item 27>

<item 28>
Michigan sign-stealing scandal winners and losers, from Jim Harbaugh to Tony Petitti (Sporting News, 2023-11-11T22:50:13+00:00)
1 Ohio State is a huge television draw and Petitti has a background in TV with the MLB Network. Petitti went heavy-handed instead, maybe a little too heavy
considering the pending legal response from Michigan.

This no doubt is risky on several fronts. The Big Ten made it clear that they still have not linked Harbaugh to any wrongdoing and that this an institutional
penalty based on the findings. The NCAA also will continue its investigation into the Wolverines. The timing of Friday's announcement also was poor – less than
24 hours before the game against Penn State. Petitti upheld sportsmanship within the conference, but it could lead to a long-term rift with Michigan.

Regardless, Petitti did the right thing.

DECOURCY: Michigan got off easy with Harbaugh suspension

Ohio State-Michigan TV ratings

With or without Harbaugh, The Game will draw ridiculous television ratings.

According to Sports Media Watch, three college football games have drew a Nielsen rating of 5.0 or better this season.
</item 28>

<item 29>
MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (Sporting News, 2023-12-03T23:24:00+00:00)
The Athletic's Ken Rosenthal reports Ohtani is "believed" to have met with the Blue Jays at the team's complex in Florida on Monday, far away from the meetings
in Nashville. The Blue Jays have been pursuing Ohtani and Juan Soto in hopes of striking a deal for one of the two stars.

Shohei Ohtani, Yoshinobu Yamamoto decision not expected until after winter meetings

Date: Monday, Dec. 4

Source: Jon Heyman, The New York Post

The baseball markets are waiting for the first major domino to fall this offseason in free agency, but it does not appear as though that will happen before the
winter meetings conclude. Jon Heyman reports that neither Shohei Ohtani not Yoshinobu Yamamoto are expected to get a deal done before the final meetings on
Wednesday.

Wade Miley back with Brewers on 1-year deal

Date: Monday, Dec.
</item 29>

<item 30>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
Officially the fourth time they've hit the woodwork, although this one wasn't quite as dramatic.

89th min: Lionel Messi draws a very contentious foul by Yuya Kubo whose tackle from behind looked clean but draws a whistle regardless. Messi's delivery from a
deep central position is floated in and headed out by Matt Miazga for a corner.

The ensuing set-piece is played short and eventually comes to Messi whose deep delivery is seeking the far corner but nervously tapped wide by Roman Celentano.
Eventually, a foul by Messi ends the chance and leaves Santiago Arias rolling around on the ground.

88th min: Two more changes for FC Cincinnati as Dominique Badji enters for Luciano Acosta, whose night is done a few minutes early despite trailing by a goal in
the Golden Boot race. Malik Pinto also comes on for Brandon Vazquez.
</item 30>

<item 31>
Shohei Ohtani rumors tracker: Latest news, updates on free agent's MLB future (Sporting News, 2023-11-27T21:20:11+00:00)
Well, another sport-shaking signing. They already poached Craig Counsell from the rival Brewers to be their new manager, and it would be shocking if they didn’t
make a corresponding player-acquisition move. Ohtani’s at the top of the list.

Ohtani could potentially sign before Winter Meetings

Date: Nov. 11

Source: Alden Gonzalez, ESPN

Pretty much everyone in baseball would LOVE for this to happen. The team that winds up signing him, of course, will kick the Ohtani hype machine into gear ASAP.
Not only is there merchandise to sell, but the front office will use that signing to help lure other potential free agents, maybe even for a “play with Ohtani”
discount. But even for the other teams, knowing that Ohtani is off the board relatively soon into the offseason would allow them to shift to other priorities,
like trading for Juan Soto or deciding which free-agent pitchers to pursue with the money that might have been earmarked for Ohtani.
</item 31>

<item 32>
Manchester United face Galatasaray with high hopes but bad memories (The Guardian, 2023-11-27T22:30:42+00:00)
In 2020‑21, they lost their final two group games and were eliminated, while back in 2015-16, Wolfsburg won the deciding group match to knock out United.

Mauro Icardi celebrates scoring the winner for Galatasaray in their 3-2 win at Old Trafford in early October. Photograph: Darren Staples/AFP/Getty Images

When it comes to pressure in the Champions League of late, United do not cope well and there are few events trickier than a night in Istanbul. Pallister smiled
at a bell boy at the team hotel and got a finger across the throat in response, Brian McClair had a cleaner bang on his bedroom ceiling in the night and other
players received numerous phone calls to disrupt their sleep. The current squad could face the same level of malevolence and need to be prepared.

United have done little learning in recent times, repeating the same failures in Europe’s elite competition.
</item 32>

<item 33>
From Ten Hag’s future to a leaking roof: Ratcliffe’s Manchester United in-tray (The Guardian, 2023-12-25T10:00:20+00:00)
skip past newsletter promotion Sign up to Football Daily Free daily newsletter Kick off your evenings with the Guardian's take on the world of football Privacy
Notice: Newsletters may contain info about charities, online ads, and content funded by outside parties. For more information see our Newsletters may contain
info about charities, online ads, and content funded by outside parties. For more information see our Privacy Policy . We use Google reCaptcha to protect our
website and the Google Privacy Policy and Terms of Service apply. after newsletter promotion

Manchester United’s century old stadium needs an upgrade. Photograph: Greig Cowie/Shutterstock

Communications

The Glazers treat a microphone or TV camera as United fans do Liverpool or Manchester City: as a fierce enemy. No family member has given a press conference or
interview during their 18-year tenure.
</item 33>

<item 34>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
Messi takes it but puts it way over the crossbar. A bit rusty?

57th min: Jean Mota has a shot from distance, and it looks to be a vicious knuckler with some dip, but it goes just wide.

55th min: HERE COMES LIONEL MESSI! He will enter with around 35 minutes to save Inter Miami's season, replacing Tomas Aviles in a very attacking change. Jean
Mota also comes on to replace David Ruiz, which is harsh as the young midfielder had been very good.

50th min: Chance, FC Cincinnati! DRAKE CALLENDER MAKES A MASSIVE DOUBLE SAVE! FC Cincinnati are RIGHT on the doorstep, but he comes up huge twice! Aaron
Boupendza is the most aggrieved, as his follow-up came from directly in front of the goal but he was stymied by Callender's outstretched right foot!
</item 34>

<item 35>
Moneyline Betting - What is the Moneyline and How Does it Work? (Sporting News, 2023-11-01T21:25:48+00:00)
New Information: Changes in factors like player injuries, player substitutions, or even changes in weather conditions can affect the perceived outcome of an
event. When such information becomes public, sportsbooks may adjust the odds accordingly.

Changes in factors like player injuries, player substitutions, or even changes in weather conditions can affect the perceived outcome of an event. When such
information becomes public, sportsbooks may adjust the odds accordingly. Professional Bettors: Large wagers from sharp bettors or professional gamblers can
cause the lines to shift. These individuals often have insights or information that can influence the odds.

Large wagers from sharp bettors or professional gamblers can cause the lines to shift. These individuals often have insights or information that can influence
the odds. Initial Miscalculation: Sometimes, the initial odds set by oddsmakers may be perceived as offering value to bettors. In such cases, heavy betting on
one side might indicate that the initial odds were potentially "off," prompting an adjustment.
</item 35>

<item 36>
MLB Betting Sites & Apps - The Best Baseball Sportsbooks 2023 (Sporting News, 2023-10-24T22:32:27+00:00)
Some examples of popular MLB futures odds and proposition bets include:

World Series: You can bet on which team you believe will become the next World Series champion. You’ll find World Series futures odds for these nearly as soon
as the previous World Series comes to an end, and they’ll change based on offseason moves, team news, team performance, and more.

You can bet on which team you believe will become the next World Series champion. You’ll find World Series futures odds for these nearly as soon as the previous
World Series comes to an end, and they’ll change based on offseason moves, team news, team performance, and more. MVP: Wager on the player you believe will take
home the Most Valuable Player award for the season. This bet can be a fun way to keep tabs on certain players throughout the entire season.

Wager on the player you believe will take home the Most Valuable Player award for the season. This bet can be a fun way to keep tabs on certain players
throughout the entire season.
</item 36>

<item 37>
Chicago Fire vs Inter Miami live score, result, updates, highlights from Lionel Messi in MLS match (Sporting News, 2023-10-04T23:33:00+00:00)
🤔 pic.twitter.com/Svq79fvbBG — Major League Soccer (@MLS) October 4, 2023

1 hour to kickoff: With lineups not yet released, there is finally a report regarding Lionel Messi's availability. According to Michelle Kaufman of the Miami
Herald, Messi "did not arrive with the team" to Soldier Field. While that's not outright confirmation that he will not take part in the match, it's a very
strong indication that he will not be involved tonight.

1 hour 15 mins to kick: With lineups due imminently, and nothing to indicate if Lionel Messi is involved tonight or not, the Chicago Fire media team has jokes.
</item 37>

<item 38>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
Elsewhere, Inter Miami will be nervous about other results from around the league. Most painful is the 2-0 lead for CF Montreal over Portland, which would be a
big blow to Inter Miami, meaning they would be eliminated with anything less than a win tonight.

Inter Miami vs FC Cincinnati: First Half

43rd min: There's a goal mouth scrap that sees Roman Celentano scrambling wildly on the doorstep as the ball bounces around awkwardly, but nobody can get on the
end of it for Inter Miami.

38th min: While Inter Miami haven't generated any clear-cut chances since the Celentano save on the half-hour mark, they've remained in complete control of this
match. The broadcast shows Lionel Messi on the bench, and he looks very antsy, like he wants to enter the game badly.

Some Inter Miami players are called off the touchline to warm up, but Messi isn't one of them.

30th min: Chance, Inter Miami!
</item 38>

<item 39>
Inter Miami friendly matches for 2024 preseason: Lionel Messi to play Newell's Old Boys, China tour cancelled (Sporting News, 2023-11-30T21:41:00+00:00)
MORE: Read all the details regarding Inter Miami vs Al Nassr featuring Messi vs Ronaldo

Inter Miami friendly matches for 2024 preseason

Below are all the known fixtures that have either been confirmed by the club directly or widely reported by media.

It was anticipated that Inter Miami would embark on a two-match tour of China, but that has now been cancelled, with the trip proving too difficult logistically
to arrange. It was replaced by a friendly against fellow MLS side NYCFC to honor Lionel Messi's Ballon d'Or.

The biggest confirmed match is the meeting between Messi and rival Cristiano Ronaldo as Inter Miami announced a pair of fixtures in Saudi Arabia, including
against Ronaldo's Al Nassr on February 1.

MORE: When does Inter Miami's 2024 season begin? Lionel Messi to retake field in February

Confirmed Inter Miami preseason fixtures

Unconfirmed Inter Miami preseason fixtures reported

Date Kickoff (ET) Match Location Sat, Jan.
</item 39>

<item 40>
Top 25 MLB offseason trade candidates (Yardbarker, 2023-11-13T23:16:32+00:00)
The Padres are scaling back payroll, perhaps as much as $50M. They need multiple starting pitchers and could stand to upgrade at first base and/or designated
hitter.

Trading Soto would allow the Friars to recoup MLB-ready talent while clearing significant spending room for multiple smaller additions. It would also be a
devastating blow to the lineup. Soto overcame a relatively slow start (by his standards) to hit .275/.410/.519 with 35 home runs this year.

The Padres are still motivated to win in the short term. Barring what would be a stunning run at Ohtani, they’re not going to acquire anyone better than Soto.

President of baseball operations A.J. Preller continues to maintain they’ll explore a long-term deal. There’s nothing to suggest an extension is particularly
likely. Soto rejected a $440M offer from the Nationals before he was traded at the 2022 deadline. The price would only be higher now that he’s a year and a half
closer to free agency.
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
MLB free agency tracker: Live updates on news, rumors, signings and trades after 2023 Winter Meetings (Sporting News, 2023-12-23T23:54:00+00:00)
Shohei Ohtani and Juan Soto have already found new homes, but much of the MLB offseason has yet to play out.

Japanese pitcher Yoshinobu Yamamoto is the focus of many teams as he prepares to sign a massive deal, while Blake Snell, Cody Bellinger and Jordan Montgomery
remain on the market. The trade market is also expected to be active once more dominoes fall, with Dylan Cease, Corbin Burnes and Tyler Glasnow among starters
who could be moved this winter.

The Winter Meetings are over, but because of the timeline of major decisions by Ohtani and Yamamoto, there could be a flurry of activity leading up to the end
of the year.

MORE: Why Shohei Ohtani signed with Dodgers over Blue Jays, other suitors

Sporting News is tracking the rumors, signings and trades as MLB free agency continues. Follow along below for the latest news.
</item 42>

<item 43>
How U.S. Women’s Soccer Team Lured Emma Hayes Away From Chelsea (The New York Times, 2023-11-15T21:40:47+00:00)
She will not work with the U.S. in international windows.

“I’m here until the end,” she said in her press conference on Friday. “I haven’t died, I haven’t gone anywhere. I’m here, doing this job. My full focus and
attention is on what I do for Chelsea.”

Advertisement

Hayes could be tied up with Chelsea as late as May 25 if the London club makes the Champions League final; notably, an international window that would
theoretically be Hayes’ first in charge begins just two days later, on May 27.

However, there are ways in which the arrangement will benefit U.S. Soccer. The federation won’t owe any compensation to Chelsea, and Hayes will be fully
committed to the program, with a move to Chicago in the works for next year following the completion of her time in London. Eventually, she’s expected to
relocate to Atlanta thanks to U.S. Soccer’s planned combined headquarters and national training facility in Georgia.
</item 43>

<item 44>
Inter Miami season tickets: Lionel Messi demand causes 2024 prices soar to most expensive in world (Sporting News, 2023-10-04T22:12:56+00:00)
Lionel Messi's arrival at Inter Miami has brought with it a craze for fans to get a glimpse of one of the sport's most talented and legendary players of all
time.

Along with that skyrocketing attention comes a leap in prices, and sadly the club seems to be passing that cost on to the supporters.

In 2024, Inter Miami will sport some of the world's most expensive tickets, rivaling the prices of Champions League giants such as Barcelona, Arsenal, and other
massive clubs around Europe, while dwarfing other MLS ticket packages.

While Fox Sports reported the club has an extensive waiting list for 2024 season tickets, the massive increase in price could push out many of the team's most
dedicated supporters who have been with the team since its inception in 2020, causing massive turnover in the fanbase.

A reminder that for most clubs, season-ticket packages include only home league matches, and while members usually get first access to purchase tickets for
knockout competitions, those all come at an additional cost.
</item 44>

<item 45>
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
</item 45>

<item 46>
MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (Sporting News, 2023-12-03T23:24:00+00:00)
Rays, Mariners talking trades in winter meetings

Date: Sunday, Dec. 3

Source: Jon Morosi, MLB Network

The Mariners and Rays have been frequent trade partners in recent years, and there's a chance they could be talking shop again at the winter meetings. MLB
Network's Jon Morosi reported the teams are discussing Rays utility infielder Isaac Paredes, and potentially star left fielder Randy Arozarena, in talks to
start the winter meetings.

Jays unlikely to land both Ohtani, Soto

Date: Sunday, Dec. 3

Source: Jon Morosi, MLB Network

The Blue Jays have been among the most active names in both the Ohtani and Soto markets. And of course, those talks have had fans dreaming of a lineup that
features, Ohtani, Soto, Vladimir Guerrero Jr., Bo Bichette and George Springer.
</item 46>

<item 47>
European football: Eintracht Frankfurt hit Bayern for five in famous thrashing (The Guardian, 2023-12-09T20:46:25+00:00)
Internazionale defeated lowly visitors Udinese 4-0 with a dominant performance highlighted by a superb long-range effort from Lautaro Martínez to regain the
Serie A top spot on Saturday. Inter moved two points clear of second-placed Juventus, who had a 1-0 home win over champions Napoli on Friday.

skip past newsletter promotion Sign up to Football Daily Free daily newsletter Kick off your evenings with the Guardian's take on the world of football Privacy
Notice: Newsletters may contain info about charities, online ads, and content funded by outside parties. For more information see our Newsletters may contain
info about charities, online ads, and content funded by outside parties. For more information see our Privacy Policy . We use Google reCaptcha to protect our
website and the Google Privacy Policy and Terms of Service apply. after newsletter promotion



Inter took the lead with a penalty by Hakan Calhanoglu in the 36th minute after a foul by defender Nehuén Pérez on Martínez which was reviewed by VAR.
</item 47>

<item 48>
MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (Sporting News, 2023-12-03T23:24:00+00:00)
Passan reported a trade of Soto appears to be "edging closer to becoming a reality," and while several teams are out on him because of his large salary and
pending free-agent status, there still could be a large market for the star outfielder.

Much of the rest of the names on the trade market are arms. Dylan Cease and Tyler Glasnow are the pitchers most likely to be dealt this offseason, and Cleveland
could also hold a pair of intriguing trade chips in closer Emmanuel Clase and former Cy Young winner Shane Bieber. The Brewers have also begun trade talks for
former Cy Young winner Corbin Burnes.
</item 48>

<item 49>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
1 hour to kickoff: With lineups still yet to be released, let's take a look at one player who is, in fact, an MVP candidate for this year.

FC Cincinnati forward Luciano Acosta is one back of Denis Bouanga for the MLS goal scoring lead with two matches left, sitting on 16 for the year. With 13
assists alongside that, his 29 total goal contributions are best in the league, above the 27 of Thiago Almada and 25 of Hany Mukhtar. Acosta ranks as the
second-highest rated player by WhoScored this season across all of Major League Soccer.

You wonder if he's going to be rested tonight with the Supporters' Shield and No. 1 seed locked up. It would be devastating for him to be injured in a
meaningless game, regardless of the opponent.

"Luciano Acosta's the MVP... He's been an unbelievable player for us this year."
</item 49>

<item 50>
Chicago Fire vs Inter Miami live score, result, updates, highlights from Lionel Messi in MLS match (Sporting News, 2023-10-04T23:33:00+00:00)
15th min: Chance, Chicago Fire! HOW DID THE FIRE NOT SCORE?!? Drake Callender completely misreads the flight of a corner and undercuts the ball, but he recovers
at the near post to keep out a shot, and then Benjamin Cremaschi gets a massive block on the follow up to see the ball pop up over the crossbar.

The hosts had the ball right on the goal mouth and couldn't capitalize!

#InterMiamiCF is having such trouble clearing their lines lately… — Ian Hest (@IanHest) October 5, 2023

14th min: Inter Miami look a bit cleaner in the attack now, and they have begun to trouble the Chicago attacking third. Facundo Farias nearly has a chance at
the top of the penalty area, but he's dispossessed before he can pick out a pass or a shot. He had teammates streaking on goal.
</item 50>

<item 51>
USA squad for October friendlies 2023: USMNT roster for friendly matches vs Germany, Ghana (Sporting News, 2023-10-04T22:42:00+00:00)
0 MID Gio Reyna Borussia Dortmund (GER) 20 4 MID Malik Tillman PSV Eindhoven (NED) 6 0 FWD Brenden Aaronson Union Berlin (GER) 34 8 FWD Folarin Balogun Arsenal
(ENG) 4 2 FWD Ricardo Pepi PSV Eindhoven (NED) 18 9 FWD Christian Pulisic AC Milan (ITA) 62 26 FWD Tim Weah Juventus (ITA) 33 5 FWD Alex Zendejas Club America
(MEX) 7 1

Tyler Adams, Antonee Robinson injured for October camp

Gregg Berhalter largely has the entire first-choice player pool available for selection, with only a few injuries to work around.

There is one notable absence, as captain Tyler Adams remains sidelined with a frustrating long-term hamstring injury.
</item 51>

<item 52>
Another cruel comeback sees Newcastle perish in group of death (The Independent - Sports, 2023-12-13T22:16:07+00:00)
Christian Pulisic’s equaliser threatened to condemn them to the Europa League. Samuel Chukwueze’s winner instead meant that spot goes to AC Milan. The group of
death went down to the dying minutes, but Newcastle have perished. They had savoured a return to Europe but there will be no continental trips for them in the
spring of 2024.

And, after Kylian Mbappe’s controversial 98th-minute leveller in Paris, they can rue the loss of another lead. Once again, they may feel entitled to believe
they should have won, but for different reasons. For much of the night, they were rampant and had Milan reeling. Yet, last season’s Champions League
semi-finalists hung in the game, scored twice and hit the woodwork twice more. For Newcastle, a third consecutive defeat may come with the sense that their
injuries came at a cost.
</item 52>

<item 53>
Argentina vs Paraguay live score, result, updates, highlights from CONMEBOL World Cup qualifying (Sporting News, 2023-10-12T23:22:00+00:00)
Lionel Messi's Inter Miami teammate Diego Gomez was named to the Paraguay roster but was forced to withdraw due to injury.

Paraguay starting lineup (5-4-1): C. Coronel (GK) — I. Ramirez, G. Gomez, Balbuena, Alonso, Espinoza — R Sanchez, Campuzano, Almiron, Bareiro — Sosa.

Paraguay subs (12): Rojas (GK), Espinola (GK), R. Rojas, Alderete, Avalos, Sanabria, Villaba, Galarza, M. Rojas, A. Romero, Gimenez, Ojeda.

How to watch Argentina vs Paraguay

Following an agreement at the 11th hour of the September international break, broadcast rights for Argentina's home World Cup qualifiers in the United States
have been secured by Telemundo and Univision.
</item 53>

<item 54>
Michigan sign-stealing scandal news: Latest updates on possible Jim Harbaugh suspension from NCAA cheating investigation (Sporting News,
2023-11-06T23:58:04+00:00)
On the field, Michigan is in the midst of what could be a historic season. Off the field, the the focus has rarely been on the team's success.

An investigation into Michigan's alleged sign-stealing scheme, centered on now-fired staffer Connor Stalions, continues to evolve by the hour, with one update
after another adding another wrinkle to the saga that began in October. The Big Ten suspended coach Jim Harbaugh for three games on Friday with the team on a
plane en route to Penn State, and although Michigan had hoped to block the suspension, the Wolverines will be without their coach on the sidelines in Happy
Valley.

The Sporting News is tracking the latest updates from the Michigan sign-stealing scandal. Follow along with the newest developments below.

MORE ON MICHIGAN SIGN-STEALING:

Michigan sign-stealing scandal updates

Friday, Nov.
</item 54>

<item 55>
Inter Miami season tickets: Lionel Messi demand causes 2024 prices soar to most expensive in world (Sporting News, 2023-10-04T22:12:56+00:00)
The cheapest season ticket for Inter Miami in 2024 is $867, which works out to $51 per match across the 17 home games in the upcoming MLS season. Meanwhile, a
seat in the West Reserved section, which puts a fan in the upper deck near the middle of the pitch, is now priced at a whopping $140 per match.

According to Telemundo, this makes Inter Miami one of the most expensive tickets in the entire world. The cheapest Barcelona season ticket, for example, can be
had for $377 for the season. Even while their prices are muted thanks to the next few seasons being played outside the under-construction Camp Nou, they are
still just 25% cheaper than tickets to Barcelona's famed home ground.

One of Europe's most expensive tickets can be found at Tottenham, thanks in part to the brand new state-of-the-art Tottenham Hotspur Stadium, and even then its
cheapest ticket is around $974, while its most expensive package comes out to $2,498 for the year.
</item 55>

<item 56>
MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (Sporting News, 2023-12-03T23:24:00+00:00)
MLB's winter meetings are always a prime time for moves to happen as many of the top executives, players and agents all come together at the same spot.

Last year's winter meetings wound up being explosive. Aaron Judge, Justin Verlander, Trea Turner and Xander Bogaerts all came away with new contracts.

This year's winter meetings could wind up being similarly busy. There is a growing sense Shohei Ohtani could sign during the winter meetings, and a move of that
magnitude could kick off the next wave of moves. There's also a number of top players on the trade market, including star Padres outfielder Juan Soto.

Starting Sunday, Dec. 3, and running through Wednesday, Dec. 6, expect MLB's offseason to really kick into high gear.

WINTER MEETINGS: Shohei Ohtani rumors, Juan Soto trade destination come to forefront

Sporting News will be tracking all the latest news and rumors from the 2023 Winter Meetings.
</item 56>

<item 57>
Champions League permutations, scenarios: What teams need to qualify from groups for 2023/24 Round of 16 stage (Sporting News, 2023-12-12T21:28:00+00:00)
Paris Saint-Germain join them in the knockouts after a 1-1 draw between the teams at Signal Iduna Park — a result that also confirmed Dortmund as group winners.

Newcastle were briefly in second spot during the final matchday before letting their lead slip to AC Milan, who snatched the Europa League spot in the process.

The Rossoneri finished level on points with PSG but behind them based on their head-to-head tiebreaker.

Results

Date Fixture/Result Sept. 19 Milan 0-0 Newcastle Sept. 19 PSG 2-0 Dortmund Oct. 4 Dortmund 0-0 Milan Oct. 4 Newcastle 4-1 PSG Oct. 25 PSG 3-0 Milan Oct. 25
Newcastle 0-1 Dortmund Nov. 7 Dortmund 2-0 Newcastle Nov. 7 Milan 2-1 PSG Nov. 28 PSG 1-1 Newcastle Nov. 28 Milan 1-3 Dortmund Dec.
</item 57>

<item 58>
Michigan sign-stealing scandal news: Latest updates on possible Jim Harbaugh suspension from NCAA cheating investigation (Sporting News,
2023-11-06T23:58:04+00:00)
We are unable to comment further regarding this personnel matter." — Jesse Dougherty (@dougherty_jesse) November 4, 2023

In a statement, Stalions' lawyer said that his client hoped to avoid creating more distractions for Michigan and denied that any Wolverines staffer "told anyone
to break any rules."

MORE: Who is Connor Stalions?

Stalions is accused of buying numerous tickets to scout future opponents in-person, which is against NCAA rules. The NCAA is also investigating the possibility
that Stalions appeared on Central Michigan's sideline in Chippewas gear for a game against Michigan State.

Stalions was suspended by Michigan when the news of his alleged involvement first broke.
</item 58>

<item 59>
Chicago Fire vs Inter Miami live score, result, updates, highlights from Lionel Messi in MLS match (Sporting News, 2023-10-04T23:33:00+00:00)
Inter Miami match live, providing score updates, commentary and highlights as they happened.

Chicago Fire vs. Inter Miami final score

Score Goal scorers Chicago Fire 4 Shaqiri (50', 73'),

Haile-Selassie (62', 66') Inter Miami 1 J. Martinez (53')

Starting lineups:

Chicago Fire (4-2-3-1, right to left): 34. Brady (GK) — 24. Dean, 16. Omsberg, 5. Czichos, 6. Navarro — 26. Doumbia, 30. G. Gimenez — 17. B. Gutierrez
(Haile-Selassie, 55'), 10. Shaqiri, 21. Herbers (Teran, 85') — 19. Koutsias (Przybylko, 69').
</item 59>

<item 60>
Chicago Fire vs Inter Miami live score, result, updates, highlights from Lionel Messi in MLS match (Sporting News, 2023-10-04T23:33:00+00:00)
Chicago Fire starting lineup (4-2-3-1): Brady (GK) — Dean, Omsberg, Teran, Navarro — Doumbia, G. Gimenez — B. Gutierrez, Shaqiri, J. Torres — Kamara.

Chicago Fire subs (9): Richey (GK), Teran, Haile-Selassie, Casas Jr, Aceves, Burks, Souquet, Przybylko, Kamara.

The status of Lionel Messi is uncertain, but it feels unlikely that he will be involved given recent matches. He could, however, be more ready for action over
the weekend when Inter Miami face FC Cincinnati.

Inter Miami will definitely be without the services of both Jordi Alba and Leonardo Campana who are both out with muscle injuries. Midfielder Gregore has
returned to training after months on the sideline with a foot injury, and could be involved in the coming matches as he ramps up his fitness.
</item 60>

<item 61>
Champions League permutations, scenarios: What teams need to qualify from groups for 2023/24 Round of 16 stage (Sporting News, 2023-12-12T21:28:00+00:00)
ET).

The teams will be divided into group winners and second-place finishers, with each runner-up drawn against a group winner. No team can be drawn against anyone
from the same country until at least the quarterfinals. Third-place finishers in each group will drop into the Europa League playoff round.
</item 61>

<item 62>
Inter Miami friendly matches for 2024 preseason: Lionel Messi to play Newell's Old Boys, China tour cancelled (Sporting News, 2023-11-30T21:41:00+00:00)
With the 2023 MLS season closing earlier than expected for Inter Miami, eliminated from playoff contention, Lionel Messi will have significant time off before
the new campaign begins in February 2024.

With every new season come preseason friendlies, as the players hope to ramp up their match fitness prior to the start of the coming campaign. Players need game
time to build their bodies to the point where they can play full 90-minute matches, especially when they are contesting multiple games a week.

Inter Miami's preseason will be watched with extra observation as Messi draws considerable attention wherever he goes, home or abroad. The Argentina star had
looked like being part of a tour of China, although that's no longer the case, while the prospect of facing a familiar side from home is a tantalising one.

The Sporting News has compiled all the known preseason matches either confirmed or reported prior to the start of Inter Miami's 2024 season.
</item 62>

<item 63>
Champions League permutations, scenarios: What teams need to qualify from groups for 2023/24 Round of 16 stage (Sporting News, 2023-12-12T21:28:00+00:00)
Feyenoord 6 2 0 4 -1 6 4. Celtic 6 1 1 4 -10 4

Atletico Madrid and Lazio confirmed themselves as the two qualifiers for the Round of 16 before the final matchday. Top spot in Group E was decided by their
showdown in the Spanish capital on December 13, with Atleti winning 2-0. Feyenoord finish third and drop into the Europa League.

Results

Date Fixture/Result Sept. 19 Feyenoord 2-0 Celtic Sept. 19 Lazio 1-1 Atletico Oct. 4 Atletico 3-2 Feyenoord Oct. 4 Celtic 1-2 Lazio Oct. 25 Feyenoord 3-1 Lazio
Oct. 25 Celtic 2-2 Atletico Nov. 7 Atletico 6-0 Celtic Nov.
</item 63>

<item 64>
Chicago Fire vs Inter Miami live score, result, updates, highlights from Lionel Messi in MLS match (Sporting News, 2023-10-04T23:33:00+00:00)
Shaqiri brace ✔️



The @ChicagoFire are cruising in front of a packed house at @SoldierField. pic.twitter.com/nvBj5ZB4E3 — Major League Soccer (@MLS) October 5, 2023

68th min: Suddenly trailing by two goals, Gerardo Martino makes a pair of changes, bringing on Jean Mota and Nick Stefanelli for Dixon Arroyo and Robert Taylor.

66th min: GOAL! CHICAGO FIRE! The hosts take a commanding lead on another defensive calamity at the back for Inter Miami! The substitute Maren Haile-Selassie
has his second, and it's all too easy for the Chicago Fire! A lateral cross from Fabian Herbers is inch-perfect to thread around both defenders, and
Haile-Selassie slides in to finish.

Drake Callender gets a slight touch on the ball, but he can't keep it out.

Another one for Maren Haile-Selassie! 🔥
</item 64>

<item 65>
Chicago Fire vs Inter Miami live score, result, updates, highlights from Lionel Messi in MLS match (Sporting News, 2023-10-04T23:33:00+00:00)
The Chicago Fire haven't yet been able to take advantage.

Kickoff: A huge game in the MLS playoff race is under way from Soldier Field! The NFL venue in the Windy City is sold out.

"Drop a photo that will create FOMO."



Admin: pic.twitter.com/PDqEVFTteJ — Chicago Fire FC (@ChicagoFire) October 5, 2023

Chicago Fire vs. Inter Miami: Pre-match commentary, analysis, stats, and more

10 mins to kickoff: With both these clubs looking to reach the playoffs, they will be keeping a close eye on other results around the Eastern Conference
tonight. They're not going according to plan.

Charlotte FC, who sat 14th coming into tonight's match, lead Toronto FC 2-0, which for the moments jumps them above Inter Miami.
</item 65>

<item 66>
Point Spread Betting - What is a Point Spread Bet? (Sporting News, 2023-11-01T22:50:52+00:00)
Blackhawks bets win if they either triumph outright or lose by only one goal. If the score is Canadiens 3, Blackhawks 2, Blackhawks bets win since the
Canadiens' one-goal victory doesn't cover the 1.5-goal spread. A 4-1 win for the Canadiens would mean they covered the spread by a 3-goal margin.

See more: Tonight's NHL betting lines

Point spread odds in soccer

In a hypothetical MLS game between LA Galaxy and Atlanta United, LA Galaxy is set as a -1 favorite on the goal line. They'd need to win by 2+ goals for bets on
them to succeed. Atlanta United bets win if they either triumph outright or lose by a single goal.

With a score of LA Galaxy 2, Atlanta United 1, Atlanta bets win. However, a 3-1 win for LA Galaxy covers the spread with a 2-goal victory margin.
</item 66>

<item 67>
Another cruel comeback sees Newcastle perish in group of death (The Independent - Sports, 2023-12-13T22:16:07+00:00)
Sign up to Miguel Delaney’s Reading the Game newsletter sent straight to your inbox for free Sign up to Miguel’s Delaney’s free weekly newsletter Please enter a
valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and updates from The Independent. Read our
privacy notice Thanks for signing up to the

Football email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

It was the sequel Newcastle United did not want, the second cruel comeback in as many Champions League games. For some 45 minutes, including half-time, they
could savour the sight of a table that showed them in second, permitting them to imagine a date with Real Madrid or Bayern Munich in the knockout stages. And
then, little more than half an hour, they were ejected from Europe altogether.

Christian Pulisic’s equaliser threatened to condemn them to the Europa League.
</item 67>

<item 68>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
Malik Pinto also comes on for Brandon Vazquez.

Teammates Acosta and Aaron Boupendza are jawing at each other as the change is made, which might be an alarming sign for FC Cincinnati with the playoffs on the
horizon.

84th min: Roman Celentano absorbs a yellow card for time wasting as he stands over a goal kick, much to the delight of the home crowd.

79th min: GOAL! FC CINCINNATI! Drake Callender makes another sensational save, but this time he can't keep Inter Miami level! Callender parries Yuya Kubo's
initial effort, but he drives it right into the path of Alvaro Barreal, and he buries the follow-up low into the far corner, and now Inter Miami are in very hot
water!

CF Montreal are leading the Portland Timbers 3-0, and therefore Inter Miami must win or they are officially OUT of the playoff race!
</item 68>

<item 69>
Inter Miami friendly matches for 2024 preseason: Lionel Messi to play Newell's Old Boys, China tour cancelled (Sporting News, 2023-11-30T21:41:00+00:00)
According to Argentine journalist German Balcarce of River Plate publication RMG, the match will take place on January 20 and will be played at AT&T Stadium,
the home of the Dallas Cowboys. However, with the El Salvador friendly, which is confirmed by the club, happening literally the day before in El Salvador, it
would be impossible for Inter Miami to play this match as reported unless they split the squad.

The match would supposedly be the second leg of a two-part trip for River Plate, who will also meet Liga MX club Deportivo Guadalajara (formerly Chivas) on
January 17 at the same venue. This will be updated with any additional information on whether this match will be moved to another day or nixed entirely.
</item 69>

<item 70>
Yankees Gear Up for 2024 Season After Horrendous Year, But Could Letting This Star Go Spell Another Big Mistake? (Essentially Sports, 2023-10-10T22:30:19+00:00)
The performance from Gleyber has been crucial in a season filled with injuries on both fronts. But the Yankees are not favoring his services for the upcoming
season. There are two reasons behind the interest of the Miami Marlins and the push for lower spending. As mlbtraderumors.com suggests, Torres is expected to
earn $15.3 million next year; his trade could save the Yankees some money. The Marlins have been interested in him for a long time, and the Pinstripes can have
a good deal for the outfielder. Considering the advantages, this appears promising. However, is it a worthwhile endeavor? Should the New York Yankees Trade
Gleyber Torres Ahead of the New Season? Nothing has worked well for the New York Yankees this season. They had their worst finish in seven years, even after
having all the resources. The Yankees are seeking a shift in their strategy, which has exceeded their initial expectations.
</item 70>

<item 71>
Chicago Fire vs Inter Miami live score, result, updates, highlights from Lionel Messi in MLS match (Sporting News, 2023-10-04T23:33:00+00:00)
Additionally, the New York Red Bulls are beating Eastern Conference leaders FC Cincinnati 2-0, a shocking result that has the Red Bulls, for the moment, jump
above Chicago into 11th on 37 points.

This is our kind of party 🥳@Audi I #RBNY pic.twitter.com/252EosDLp2 — New York Red Bulls (@NewYorkRedBulls) October 5, 2023

25 mins to kickoff: While much of the focus has been on Inter Miami, the Chicago Fire are fighting for a playoff spot too. They sit 11th in the table, and could
jump into a postseason position with a victory tonight. A draw could do the trick too if they get help from outside.

“These are the best games to play all the time,” Chicago Fire star Xherdan Shaqiri said Monday in his media availability. “As a player, you want these kinds of
final games and to play for something.
</item 71>

<item 72>
Champions League permutations, scenarios: What teams need to qualify from groups for 2023/24 Round of 16 stage (Sporting News, 2023-12-12T21:28:00+00:00)
Galatasaray knew that if they beat Copenhagen at Parken they would go through but Lukas Lerager scored the only goal in a 1-0 win for the hosts

Manchester United are out of Europe altogether after a limp display against Bayern at Old Trafford, where Kingsley Coman sealed a 1-0 win for Thomas Tuchel's
side.

Results

Date Fixture/Result Sept. 20 Galatasaray 2-2 FC Copenhagen Sept. 20 Bayern Munich 4-3 Manchester United Oct. 3 Manchester United 2-3 Galatasaray Oct. 3 FC
Copenhagen 1-2 Bayern Munich Oct. 24 Galatasaray 1-3 Bayern Munich Oct. 24 Manchester United 1-0 FC Copenhagen Nov. 8 Bayern Munich 2-1 Galatasaray Nov. 8 FC
Copenhagen 4-3 Manchester United Nov. 29 Galatasaray 3-3 Manchester United Nov.
</item 72>

<item 73>
How U.S. Women’s Soccer Team Lured Emma Hayes Away From Chelsea (The New York Times, 2023-11-15T21:40:47+00:00)
There is the possibility of Hayes retaining a connection to the club via some sort of ambassadorial role, but it’s likely contingent upon a lack of conflict
with the USWNT role and responsibilities. Under American Todd Boehly’s co-ownership, expanding Chelsea’s profile and reach in the U.S. would make sense,
especially with USWNT internationals Catarina Macario and Mia Fishel playing their club football there — and CBS Sports holding WSL rights.

There is, for now, an immediate task for Hayes to focus on. Chelsea faces off against Real Madrid on Wednesday for their first match of the UWCL Champions
League group stage. Her full American arrival will not come for another half a year after that.

(Top photo: Julian Finney/Getty Images)
</item 73>

<item 74>
French soccer players back African mobile video network StarNews Mobile in $3M round (TechCrunch, 2023-10-30T19:14:32+00:00)
This funding will equip the Los Angeles-based company, currently with 40 employees, to better support its creators and gradually enhance payouts in the coming
years, a crucial step in bolstering the region’s creative industry.

Additionally, in a press statement, Kamgaing outlined the startup’s expansion plans, noting its intent to strengthen its dominant presence in Francophone Africa
while quickly expanding across strategic markets like Nigeria and Ghana. StarNews is looking to be in 11 markets by next year, the chief executive remarked on
the call.

Janngo Capital, an Africa-focused venture capital firm, led the pre-Series A funding round. Other notable investors, such as soccer players Aurélien Tchouaméni
of Real Madrid, Jules Koundé of Barcelona and Mike Maignan from AC Milan, all affiliated with athlete representation agency Excellence Sport Nation,
participated in the round.
</item 74>

<item 75>
Argentina vs Paraguay live score, result, updates, highlights from CONMEBOL World Cup qualifying (Sporting News, 2023-10-12T23:22:00+00:00)
Gomez does well to dispossess Messi, but the Argentine is first back on the loose ball, expertly shielding the ball with his body, and Gomez obliges by barging
in from behind.

With the set-piece, Messi hits the woodwork! Carlos Coronel is helpless to do anything but watch, rooted to the spot, and he sees it sail by him and strike the
outside of the left post!

Gio Lo Celso comes on for Argentina to replace Rodrigo de Paul, who had a very good match.

89th min: As this game sputters towards a conclusion, Emiliano Martinez has set a new national team record for a shutout streak, crossing 609 minutes of play
without conceding a goal. It's an impressive mark nonetheless, but in fairness, he's had almost nothing to do tonight, making just one (admittedly impressive)
save.

Argentina have not conceded a single goal since the 2022 World Cup final. Four minutes of stoppage time are shown.
</item 75>

<item 76>
European roundup: Bellingham helps Real Madrid go top while Bayern draw (The Guardian, 2023-09-30T21:17:47+00:00)
If you already have the Guardian app, make sure you’re on the most recent version.

In the Guardian app, tap the Menu button at the bottom right, then go to Settings (the gear icon), then Notifications.

Turn on sport notifications. Was this helpful? Thank you for your feedback.

“After the break, we were more compact and certainly more energetic, hungrier and more determined,” Milan’s coach, Stefano Pioli, told DAZN. “That is a great
sign when playing every three days and it was a fully deserved victory.”

Milan suffered a potential injury blow as the midfielder Ruben Loftus-Cheek limped off in the first half. “It would be a shame if we lost Ruben, he felt a
twinge near the groin area,” Pioli said. “Unfortunately, injuries tend to come when players are in good shape.”
</item 76>

<item 77>
Chicago Fire vs Inter Miami live score, result, updates, highlights from Lionel Messi in MLS match (Sporting News, 2023-10-04T23:33:00+00:00)
"I just don't have them."



🤔🧐🤨#InterMiamiCF #Messi𓃵 pic.twitter.com/U7doZYX491 — Franco Panizo (@FrancoPanizo) October 4, 2023

Chicago Fire vs. Inter Miami lineups & team news

Frank Klopas has rotated his two young attackers, Brian Gutierrez and Jairo Torres along with famed Swiss international Xherdan Shaqiri in the attack. He has
also done his best to keep his striker stop rolling along with Kei Kamara and Georgios Koutsias alternating up front and MLS veteran Kacper Przybylko coming off
the bench.

Injuries to defenders Mauricio Pineda and Miguel Navarro, plus striker Victor Bezerra, will keep them out for today's match, while Chris Mueller is done for the
year with a hip problem.
</item 77>

<item 78>
Michigan sign-stealing scandal winners and losers, from Jim Harbaugh to Tony Petitti (Sporting News, 2023-11-11T22:50:13+00:00)
According to ESPN.com, Stalions allegedly purchased tickets to more than 35 games involving Big Ten and potential CFP opponents.

Photos also surfaced os a person who resembles Stalions on the Central Michigan sideline during the Chippewas' opener against Michigan State on Sept. 1. Central
Michigan has yet to confirm who that person was, another layer to a wild Stalions story that has supplied endless meme and conspiracy material on social media.

Stalions might be the fall guy who saved Michigan from further wrath from the Big Ten and NCAA or the reason the Wolverines' national championship season
unraveled. That fate is yet to be determined, but at minimum he will be one of those controversial names we'll never forget, like Harvey Updyke and Nevin
Shapiro.

Jim Harbaugh

On one hand, Harbaugh could serve his second suspension within one season and further NCAA punishment could be coming down the line.
</item 78>

<item 79>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
Arias, 4. Hagglund, 21. Miazga, 32. Murphy, 31. Barreal (Halsey, 81') — 5. Nwobodo, 10. Acosta (Badji, 88'), 93. Moreno (Kubo, 65') — 19. Vazquez (Pinto, 88'),
17. Santos (Boupendza, 46').

Inter Miami vs FC Cincinnati live updates, highlights, commentary

FULLTIME: Inter Miami 0-1 FC Cincinnati

Inter Miami are made to rue their early missed chances, as Alvaro Barreal's 78th-minute goal is enough to secure victory for FC Cincinnati.

In the process, Inter Miami are officially OUT of the MLS playoff race, as tonight's defeat coupled with CF Montreal's 4-0 victory over Portland are enough to
see them eliminated from contention.
</item 79>

<item 80>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
30th min: Chance, Inter Miami! Facundo Farias forces Roman Celentano into a full-stretch save! A right-footed blast sees the FC Cincinnati goalkeeper make his
first big stop. It's an utter siege from Inter Miami through the opening half-hour! Supporters' Shield winners FC Cincinnati have barely survived thus far!

28th min: Obinna Nwobodo is booked for a very late tackle on Facundo Farias in transition. He has to watch himself, as he gives the referee a sarcastic
applause, which is a good way to draw the official's ire and get sent off.

26th min: Inter Miami have another good set-piece opportunity as the rain begins to fall hard at Inter Miami. It's really coming down in South Florida, and more
could be on the way. Sergio Busquets takes it and blasts it straight into the wall.

Inter Miami fans chant "Mess, Messi" as they have a free kick!
</item 80>

<item 81>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
Randy Mueller raised the thought last week, recalling examples from his career as a GM when offering a pick one round higher than a prospect’s actual draft
round proved alluring. Detroit used a third-round choice for Hooker, who is recovering from ACL surgery. Hooker would have been valued higher if healthy. Could
that be true again at some point in the future?

• News that Indianapolis Colts rookie quarterback Anthony Richardson might undergo season-ending shoulder surgery could carry a silver lining. Richardson got to
play enough for the Colts to evaluate where he stands, but if he shuts it down for the season, neither he nor the team would have to suffer through a full
season of growing pains. Gardner Minshew’s three-pick game against Jacksonville on Sunday works against the idea Indy is better positioned to compete with the
journeyman in the lineup, but most coaches and execs I’ve spoken with believe that to be the case in the short term.
</item 81>

<item 82>
MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (Sporting News, 2023-12-03T23:24:00+00:00)
Morosi reports Shohei Ohtani is "likely to decide on a team within the next week," according to a source.

Status quo on Yankees' Juan Soto trade talks

Date: Sunday, Dec. 3

Source: Jon Heyman, New York Post

The Yankees reportedly are pushing hard to acquire Juan Soto from the Padres, but Heyman says the teams haven't spoken since San Diego requested a six-player
package in return for Soto and Trent Grisham. That ask included pitchers Michael King and Drew Thorpe, who the Yankees aren't inclined to move. Stay tuned...

Shohei Ohtani field growing smaller

Date: Friday, Dec. 1

Source: Jeff Passan, ESPN

It has been expected since before he hit free agency that Ohtani would set the record for the largest fully guaranteed contract in North American sports
history, with Passan reporting the deal could reach as much as $600 million.
</item 82>

<item 83>
Yankees Gear Up for 2024 Season After Horrendous Year, But Could Letting This Star Go Spell Another Big Mistake? (Essentially Sports, 2023-10-10T22:30:19+00:00)
One name that is making the rounds for an exit is Gleyber Torres. Notably, the 26-year-old avoided arbitration ahead of the 2023 season and signed a $9.95
million contract. It was a brilliant move, given the requirements of the Bronx Bombers. Torres fulfilled it for most of the season to finish it on a high,
scoring 90 runs, 25 home runs, and 68 RBIs at an average of 0.273 and an OPS of 0.800. Torres also finished at the top of the batting charts for the team,
alongside captain Aaron Judge, clinching the most hits and recording an OBP of 0.347. The infielder also finished second in the fielding department behind the
team’s Gold Glove prospect, Anthony Volpe. The seasoned player made 80 double plays, with 563 chances created at a fielding percentage of 0.975.
</item 83>

<item 84>
Michigan sign-stealing scandal news: Latest updates on possible Jim Harbaugh suspension from NCAA cheating investigation (Sporting News,
2023-11-06T23:58:04+00:00)
Michigan noted that regarding evidence, there is nothing it is aware of to claim athletics personnel at Michigan committed the allegations, and said the rule
pertaining to electronic recordings of games is limited to the use of field equipment used by the institution for the game it is currently playing. It also said
Michigan has not seen much evidence, but rather has just heard a summary of second- and third-hand information.

The letter also said given the use of sign decoding by other universities, there is little reason to believe Stalions' efforts proved meaningful, and pointed
out the teams' average margin of victory since Stalions was suspended. It said the information obtained is "at most a reflection of information that teams can
and easily do obtain through public and permissible sources," and because of that it is "highly dubious" that Stalions' observations would have a "material
effect on the integrity of the competition."
</item 84>

<item 85>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
GO DEEPER Behind the AI magic that lets Amazon's Prime Vision show the NFL like never before

• Buffalo Bills: Are the defensive injuries too much to overcome?

What I think: The rest of the conference is the key variable. The Bills are diminished. They have imperfections. But Buffalo already defeated the Dolphins. The
other AFC teams aren’t exactly peaking. Kansas City and Cincinnati appear easier to defend this season than in the recent past. We’ll see how well the Dolphins
hold up. This can still be Buffalo’s season.

Exec comment: “Matt Milano and Tre’Davious White, those are huge injuries for that football team. The Bills are not as dominant as they felt going into it with
so many injuries on defense. But the division they are in, they will still be able to slug it out and get to where they need to go. Nobody has really emerged in
the AFC to unseat these teams at the top.”
</item 85>

<item 86>
Chicago Fire vs Inter Miami live score, result, updates, highlights from Lionel Messi in MLS match (Sporting News, 2023-10-04T23:33:00+00:00)
That was nearly a big chance for the hosts.

Kamal Miller has been exceptional so far tonight.#InterMiamiCF — Alex Windley (@aaw_1998) October 5, 2023

23rd min: Chance, Inter Miami! Noah Allen nearly produces the vertical ball of the century, slicing up the Fire defense to find DeAndre Yedlin streaking at the
far post, and while the American international slides to keep the ball in play, which Chris Brady spills, Josef Martinez can't quite reach the loose ball before
it's cleared. They were so close to slamming that home!

21st min: The Fire nearly create another chance, with two players combining down the left to beat DeAndre, but the cross to the feet of a leaping Fabian Herbers
is put wide of the post. The German attempted a leaping karate kick but couldn't get the contact right.

15th min: Chance, Chicago Fire! HOW DID THE FIRE NOT SCORE?!?
</item 86>

<item 87>
Michigan sign-stealing scandal news: Latest updates on possible Jim Harbaugh suspension from NCAA cheating investigation (Sporting News,
2023-11-06T23:58:04+00:00)
OFFICIAL: Jim Harbaugh suspended for the remaining three regular season games.



"Michigan has been found in violation of the Big Ten Sportsmanship Policy for conducting an impermissible, in-person scouting operation over multiple years..."
https://t.co/htnUkshmnF — Chris Vannini (@ChrisVannini) November 10, 2023

Jim Harbaugh joins Michigan for trip to State College

According to the sleuths on the ground in Ann Arbor, Harbaugh is on the team bus and heading to the airport with his team as Michigan awaits word on a potential
suspension.

Jim Harbaugh boarding the bus pic.twitter.com/CWBJbwEEhi — Austin Meek (@byAustinMeek) November 10, 2023

Michigan still awaiting word from Big Ten

According to ESPN's Adam Rittenberg, Michigan still hasn't heard about an impending punishment from the Big Ten as its 1 p.m. ET flight looms.
</item 87>

<item 88>
Shohei Ohtani rumors tracker: Latest news, updates on free agent's MLB future (Sporting News, 2023-11-27T21:20:11+00:00)
20

Source: Ken Rosenthal, The Athletic

Buried at the bottom of Rosenthal’s piece on what an Ohtani contract might look like — incentives, opt-outs and all sorts of stuff — is this little bit of
reporting:

An agreement at the winter meetings in Nashville the first week of December would be the ideal outcome for MLB, but not necessarily for Ohtani. He perhaps will
be better off waiting for the signing of Japanese righty Yoshinobu Yamamoto, who is expected to be posted for free agency as soon as Monday, triggering a 45-day
window for teams to negotiate with him. Losing out on the 25-year-old Yamamoto, who could command more than $200 million, might put certain teams on tilt,
improving the landscape for Ohtani.

Interesting, certainly.

Mariners out of the Ohtani chase?

Date: Nov.
</item 88>

<item 89>
Argentina vs Paraguay live score, result, updates, highlights from CONMEBOL World Cup qualifying (Sporting News, 2023-10-12T23:22:00+00:00)
Meanwhile, Fabrizio Romano also shot it down from a journalistic standpoint.

There isn't enough of a break for him to reasonably integrate with Barcelona, and at 36 years old he's sure to welcome the extended time off.

Tata Martino on rumors of Messi playing on loan with Barcelona this winter:



"Is he going for fun? Maybe he's going to visit Barcelona. Other than that, I don't know anything else about it." pic.twitter.com/qJwoJOwkC6 — Felipe Cárdenas
(@FelipeCar) October 8, 2023

2 hours to kickoff: Lionel Messi's club Inter Miami were eliminated from MLS playoff contention after their latest defeat, a 1-0 loss to FC Cincinnati last
weekend. Messi had missed the previous four matches but returned to the field for the final 30 minutes. He was powerless to turn the tide of the game, after
Inter Miami had missed so many gilt-edged chances in the first half.
</item 89>

<item 90>
MLB free agency tracker: Live updates on news, rumors, signings and trades after 2023 Winter Meetings (Sporting News, 2023-12-23T23:54:00+00:00)
Pavlovic added that it is very likely that Yamamoto ends up either in Los Angeles with the Dodgers, or New York with the Mets or Yankees.

Yamamoto met with Giants, won't decide on team until after Christmas

Date: Tuesday, Dec. 19

Source: Andrew Baggarly, The Athletic and Bob Klapisch, Newark Star-Ledger

San Francisco has been among the teams most heavily believed to be in on Yamamoto, and according to The Athletic's Andrew Baggarly, the team met with him in San
Francisco last week. Baggarly reported the Giants have been willing to "blow teams out of the water" to land Yamamoto, but noted he believes the crowded picture
for the Japanese ace could make it more challenging for the Giants to be the winner of the Yamamoto sweepstakes.

And fans will have to wait a bit longer before hearing a final resolution on his decision.
</item 90>

<item 91>
Chicago Fire vs Inter Miami live score, result, updates, highlights from Lionel Messi in MLS match (Sporting News, 2023-10-04T23:33:00+00:00)
“As a player, you want these kinds of final games and to play for something. We put ourselves in this position, and we have a chance to do it, so now we have to
perform.”

Also, Shaqiri confirmed he's Team Messi over Team Ronaldo.

Q: Messi or Ronaldo?



🗣️Xherdan Shaqiri (Chicago Fire): “I’m always a big Messi admirer, if I have to choose now I will go with Messi. He won the WC which was the only thing he
missed. So for sure Messi.”#Messi #InterMiamiCF pic.twitter.com/Tv4rVXddrU — Inter Miami FC Hub (@Intermiamicfhub) October 3, 2023

35 mins to kickoff: Finally lineups have been released, and Lionel Messi is not part of the Inter Miami squad. Otherwise, it's a regular starting XI for Gerardo
Martino, with Josef Martinez up front as Leonardo Campana is out with a knock.
</item 91>

<item 92>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
WHAT A SAVE DRAKE CALLENDER! Cincinnati hit on the counter again, as Brandon Vazquez brilliantly settles a ball from deep and finds Sergio Santos. The
Cincinnati forward is tackled by Tomas Aviles as he gets his shot off, and that may have put him off just enough to allow Callender to make a diving,
full-stretch stop.

End-to-end stuff so far!

9th min: Chance, Inter Miami! Oh no, Tomas Aviles has missed with the goal gaping! On a corner, the initial header drops in Aviles's lap, and he produces a
finish of real quality, whipping his leg horizontally at the bouncing ball up near his hip, but he crashes the shot off the crossbar! It had serious pace and
should have bulged the net!

Chance, FC Cincinnati! Just seconds after Aviles hit the woodwork, FC Cincinnati counter with real venom, and Sergio Santos puts his chance wide!
</item 92>

<item 93>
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
</item 93>

<item 94>
MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (Sporting News, 2023-12-03T23:24:00+00:00)
The Padres have reportedly sent Juan Soto to the Yankees in exchange for four pitchers and catcher Kyle Higashioka, according to the New York Post's Joel
Sherman. Soto immediately adds to a potent left-handed bat to a lineup sorely in need of some thump from the left side, and provides some much-needed support to
2022 AL MVP Aaron Judge.

MORE: Full Juan Soto trade details

Craig Kimbrel signs with Orioles

Date: Wednesday, Dec. 6

Source: Ken Rosenthal, The Athletic and Joel Sherman, New York Post

The Orioles are bolstering their bullpen, signing Craig Kimbrel to a one-year, $13 million deal, according to The Athletic's Ken Rosenthal. The NY Post's Joel
Sherman reported he has a $1 million buyout for 2025 and a $13 million club option. The 35-year-old right-hander amassed 23 saves in 69 innings in 2023 with a
3.26 ERA.
</item 94>

<item 95>
Chicago Fire vs Inter Miami live score, result, updates, highlights from Lionel Messi in MLS match (Sporting News, 2023-10-04T23:33:00+00:00)
Chicago are into a playoff position, while Inter Miami's playoff chances take a massive hit with the defeat. Lionel Messi's club no longer controls its own
destiny, needing outside help to make the postseason.

Via @IanHest, #InterMiamiCF would be on the brink of playoff elimination if this result holds. pic.twitter.com/xqyyY5ifzP — Kyle Bonn (@the_bonnfire) October 5,
2023

Chicago Fire vs. Inter Miami: Second Half

90th min: Facundo Farias is booked for a hip check on Miguel Navarro, which might have been a retaliation foul for Navarro's jawing at Sergio Busquets.

Three minutes of added time are shown on the board.

83rd min: Referee Joe Dickerson has to step between Sergio Busquets and Miguel Navarro as the two are jawing at each other. It wasn't hard to read Navarro's
lips as he walked away, and his words aren't repeatable here.
</item 95>

<item 96>
MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (Sporting News, 2023-12-03T23:24:00+00:00)
3

Source: Susan Slusser, San Francisco Chronicle

The Giants have missed out on big names in the past like Aaron Judge and Carlos Correa, but they are looking to turn that around in 2023 with heavy involvement
and Ohtani, among others. Per San Francisco Chronicle's Susan Slusser, teams believe the Giants "might have an edge" in the pursuit of Japanese ace Yoshinobu
Yamamoto.

Dylan Cease trade market heating up

Date: Sunday, Dec. 3

Source: Jon Morosi, MLB Network

One of the biggest names on the market early is White Sox ace Dylan Cease in trade talks. MLB Network's Jon Morosi reported three teams, the Dodgers, Braves and
Orioles, are among several involved discussing a deal for Cease as the winter meetings begin.

Rays, Mariners talking trades in winter meetings

Date: Sunday, Dec.
</item 96>

<item 97>
Chicago Fire vs Inter Miami live score, result, updates, highlights from Lionel Messi in MLS match (Sporting News, 2023-10-04T23:33:00+00:00)
Xherdan Shaqiri: “For me it’s clear, Messi and Ronaldo are the best players in the world… these guys are among the best athletes in the history of sport, along
with Michael Jordan and Tom Brady.”#cf97 #vamosfire pic.twitter.com/puTvUqC0a1 — Alex Calabrese (@amcalabrese12) October 2, 2023

1 hour 45 mins to kick: The status of Lionel Messi is unclear, but Chicago is still feeling Messi fever!

Hi from Chicago! Not sure if Messi is here (my hunch is no), but I am here to cover the Inter Miami v Fire game, and the Messi shirt 👚 ⚽️ vendors are here, too!
</item 97>

<item 98>
Michigan sign-stealing scandal winners and losers, from Jim Harbaugh to Tony Petitti (Sporting News, 2023-11-11T22:50:13+00:00)
Will Harbaugh finally take the parachute to the NFL? Those are questions bound to come up at the end of the 2023 season.

BENDER: Michigan will need Jim Harbaugh against Ohio State

Big Ten

This is the fourth football scandal in less than a calendar year.

Three former Iowa football players and a student manager were charged in an illegal sports wagering scandal. Several student-athletes face allegations of
placing bets on games in which they played in. Northwestern coach Pat Fitzgerald was fired on July 10 after a hazing investigation into the program. Fitzgerald
is suing the university for wrongful termination. Michigan State fired Mel Tucker on Sept. 27 after allegations of sexual misconduct from Brenda Tracy, a
speaker on sexual assault awareness.

Now, Michigan has a scandal on the field, and they countered with allegations that Ohio State and Rutgers leaked Michigan's signs to Purdue in last year's Big
Ten championship game.
</item 98>

<item 99>
Inter Miami season tickets: Lionel Messi demand causes 2024 prices soar to most expensive in world (Sporting News, 2023-10-04T22:12:56+00:00)
Code Section Price 2 Mid Loge $45,900 3 North Loge $42,840 4 South Loge $42,840 5 Midfield Club $7,650 6 East Field Seats $13,005 A Northwest Prime $5,440 B
Northwest Midfield $4,420 C West Sideline $2,720 D West Reserved $2,380 E East Midfield $2,635 F East Upper Midfield $2,125 G East Sideline $1,955 H East
Reserved $1,360 I North Goaline $1,054 J South Goaline $1,020 K South Stand $867 L North Stand Reserved $884

Inter Miami season tickets among most expensive in world for 2024

With the Inter Miami season-ticket cost increasing by a huge margin over its own pricing model from 2023 to 2024, the club now boasts some of the most expensive
seats in world football, also rivaling that of other major sports in the U.S.
</item 99>

<item 100>
Yankees Gear Up for 2024 Season After Horrendous Year, But Could Letting This Star Go Spell Another Big Mistake? (Essentially Sports, 2023-10-10T22:30:19+00:00)
The Yankees are seeking a shift in their strategy, which has exceeded their initial expectations. This shift encompasses alterations in both offensive and
defensive personnel, and surprisingly, it involves Gleyber Torres. Although it is a reboot button from Brian Cashman for a better 2024, should the Yankees
refraining from including Torres? The answer is simple: they should indeed because of his worth as a player. It may sound huge as they expect Torres to earn $15
million, but it is not a big ask for the multibillion-dollar Yankees. The 2009 champions can easily fulfill this request without constraining their spending.

ADVERTISEMENT Article continues below this ad

Plus, Torres is the sole option for the Yankees at second base. With limited options available in the market, the team is in the circumstances to spend more.
And if the Yankees are for other infielders, they may have to reshuffle to make their place in the squad.
</item 100>

<item 101>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
• Detroit Lions: Have they fixed their defense?

What I think: The Lions are 11.3 EPA per game better on defense from last season to this season, the second-largest gain for any team since last season. The
schedule has something to do with that, but the 2022 defense was so bad, it couldn’t stop Carolina. Detroit will win the NFC North and return to the playoffs,
which will make this season successful no matter what happens from there. But we won’t find out until the postseason just how much better the defense might be,
because the remaining schedule features so many weak offenses. That includes Chicago twice, Green Bay, Denver and Las Vegas.

Exec comment: “Yes, I do buy them. This is a league full of teams who do not really know who they are week to week. Detroit knows who they are, and they play to
their identity. Anytime you know who you are and play to that style, you have a chance to be dangerous.”
</item 101>

<item 102>
What USMNT can expect from Julian Nagelsmann, Germany in first match for new manager (Sporting News, 2023-10-06T20:56:33+00:00)
Bayern Munich have their first game back against Mainz on Saturday, as does much of the Bundesliga.

"I don't know if I'd be interested in playing against Mexico in America before [the Euros hosted] in Germany," said Bayern Munich manager Thomas Tuchel prior to
the international break. "I don't know if anyone can explain this in a way that I can understand. I don't know who decided it, but it has been decided.

"There is a difference between a busy schedule and everything away from home and in different time zones. This is at the end of the endurance. No coach in the
world at this level will say otherwise."

"I don't understand the trip to the USA — for a variety of reasons," said former Germany international Lothar Matthaus to German outlet Bild back in the summer.
"I would have tried to create a good atmosphere in Germany before the Euros.
</item 102>

<item 103>
USA squad for October friendlies 2023: USMNT roster for friendly matches vs Germany, Ghana (Sporting News, 2023-10-04T22:42:00+00:00)
MORE: All players in U.S. national team pool currently playing for a European club

Gio Reyna to make USMNT return under Gregg Berhalter

The ability of Berhalter and Reyna to work together moving forward has been a major talking point since the fallout of their saga after the 2022 World Cup.

Reyna's lack of playing time at the World Cup was exacerbated by the actions of his parents in the weeks that followed, which sparked a domestic violence
investigation of Berhalter before his eventual re-hire as national team head coach.

Now, having recovered from a leg fracture suffered in summer Nations League duty under an interim USMNT head coach, the 20-year-old Borussia Dortmund playmaker
returns to the international fold under Berhalter for the first time.

The USMNT head coach has been forthcoming about the situation, admitting upon his re-hire that the two have a "lot of work to do" but insisting time was needed
to broach the situation.
</item 103>

<item 104>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
HALFTIME: Inter Miami 0-0 FC Cincinnati

Needing victory in this match to ensure they remain in the MLS playoff picture, Inter Miami completely dominated the confirmed 2023 regular season champs but
somehow did not manage to capitalize on their overwhelming pressure. Inter Miami were so unlucky not to cash in on multiple occasions, hitting the woodwork an
insane three times, all in the first 30 minutes. Lionel Messi may yet have a job to do tonight, currently available off the bench.

FC Cincinnati had one really good look that they missed as well but otherwise were on their heels the entire 45 minutes. Head coach Pat Noonan tells the
broadcast he feels FC Cincinnati had "a lack of courage on the ball" that half, "as bad as its been all year."

Elsewhere, Inter Miami will be nervous about other results from around the league.
</item 104>

<item 105>
Chicago Fire vs Inter Miami live score, result, updates, highlights from Lionel Messi in MLS match (Sporting News, 2023-10-04T23:33:00+00:00)
The broadcast reports that Gutierrez was pulled due to a sore knee.

52nd min: PENALTY, INTER MIAMI! Handball on Jonathan Dean who blocks a shot by Benja Cremaschi! He is lucky to only get a yellow card here, as he was prone on
the ground and had his arms outstretched as he turned his back to the shot.

Josef Martinez steps up to the spot...GOAL! INTER MIAMI! The penalty is slammed into the back of the net, with Chris Brady going the wrong way as well! Chicago
had their lead for just three minutes.

50th min: GOAL! CHICAGO FIRE! DeAndre Yedlin completely loses his runner at the back post, and Xherdan Shaqiri makes him pay! The U.S. international, up the
field from the attack, had no clue that Shaqiri was making his run and dogged it back in transition.
</item 105>

<item 106>
The Soccer Star on the Verge of Breaking an 89-Year-Old Record (The New York Times, 2023-11-17T21:47:19+00:00)
They are, at least, likely to qualify for the play-offs, and therefore will have two must-win games in March to secure their first major tournament appearance
since 2000 — the summer when Haaland was born. But there’s been little in recent performances to think Norway will breeze through those play-offs.

Juve’s individual record will soon be surpassed, but captaining his side to a bronze medal at the Olympics may stand as his nation’s greatest achievement for
much longer.

GO DEEPER Erling Haaland is phenomenal - so why hasn’t he made Manchester City better?

(Top photo: Sebastian Widmann – UEFA/UEFA via Getty Images)
</item 106>

<item 107>
Shohei Ohtani rumors tracker: Latest news, updates on free agent's MLB future (Sporting News, 2023-11-27T21:20:11+00:00)
The Hot Stove dominoes have started to fall, but everyone who loves baseball — fans, players, coaches, front-office types and everyone else — is waiting for
free agent Shohei Ohtani’s decision. Where will the global superstar sign his next contract?

He’s played his entire six-year MLB career with the Angels, but his teams haven’t even sniffed the postseason and Ohtani’s made his desire to win crystal clear,
so he won’t be back. Will he chase every dollar possible, going solely by the highest offer? That seems unlikely, too. Remember, Ohtani wants to win.

Lots of teams can meet Ohtani in that middle ground, offering both lots of money — he will absolutely sign the largest contract in baseball history — and lots
of chances to compete for a World Series title (or two or three). It’s a long list.

MORE: Ranking 15 possible destinations for Shoehei Ohtani

So, the baseball world waits for news.
</item 107>

<item 108>
MLB free agency tracker: Live updates on news, rumors, signings and trades after 2023 Winter Meetings (Sporting News, 2023-12-23T23:54:00+00:00)
The Athletic's Ken Rosenthal reported Gurriel has re-signed a contract with the Diamondbacks.

According to ESPN's Jeff Passan, the deal is for $42 million over three years with a club option for a fourth year and an opt out after his second season with
the club.

Yamamoto dines with Mets owner

Date: Sunday, Dec. 17

Source: Joel Sherman, New York Post

The Mets continued their strong push for the top free agent available, Yoshinobu Yamamoto, by hosting the Japanese pitcher for dinner Saturday night at team
owner Steve Cohen's Connecticut home. Cohen and other top Mets officials previously flew to Japan to meet with Yamamoto on his home turf, so this is at least
the second time the key players have met face-to-face.

Sherman reports the bidding process for the 25-year-old "is supposed to intensify this week," with the Yankees, Dodgers, Giants, Red Sox, Phillies and Blue Jays
also in the mix.
</item 108>

<item 109>
Top 25 MLB offseason trade candidates (Yardbarker, 2023-11-13T23:16:32+00:00)
If the Sox are prepared to move on, another team could look to buy low.

He’ll make a $13M salary next year, the final guaranteed season of his contract. He’s guaranteed a $3M buyout on a $16.5M club option for 2025 and the deal
contains an $18.5M team option for the ’26 campaign.

13. Max Kepler, RF, Twins

14. Jorge Polanco , 2B, Twins

Minnesota president of baseball operations Derek Falvey has confirmed the team is paring back payroll. The Athletic’s Dan Hayes reported the organization could
end in the $125M-140M range. At the moment, they have around $120M in projected spending.

The Twins have a few ways to clear room. Trading either Kepler or Polanco would accomplish that. The former is making $10M, while the latter is playing on a
$10.5M deal.
</item 109>

<item 110>
Shohei Ohtani rumors tracker: Latest news, updates on Dodgers, Cubs & more as free agency short list emerges (Sporting News, 2023-12-01T22:05:46+00:00)
All eyes since the start of the offseason have been on Shohei Ohtani. And for the most part, there hasn't been much to see.

The two-way phenom is the most sought-after free agent in MLB history, with his combination of talent and marketability making him a franchise-changing player.

And the bidding for Ohtani could be winding down soon. Multiple reports have indicated Ohtani could sign at some point during the winter meetings, which are
scheduled to take place from Dec. 3 through Dec. 6.

Many of the top teams are expected to be in the mix for Ohtani. The Dodgers and Cubs are among the top teams expected to be aiming to sign the two-time AL MVP,
and plenty of others should continue to compete through the end to land him.

Here's the latest on Ohtani's free agency pursuits.
</item 110>

<item 111>
MLB free agency tracker: Live updates on news, rumors, signings and trades after 2023 Winter Meetings (Sporting News, 2023-12-23T23:54:00+00:00)
Twins could trade Max Kepler, Jorge Polance

Date: Sunday, Dec. 17

Source: Jon Morosi, MLB Network

The Twins are coming off an AL Central title, but could be looking to deal away two of their key players form the team. Max Kepler and Jorge Polanco could both
reportedly be on the trade market, per MLB Network's Jon Morosi, though their market could hinge on the status of other infield free agents.

Kepler appeared in 130 games for the Twins, and posted an impressive .260/.332/.484 slash line with 24 homers for Minnesota. Polanco was moved to an infield
utility role with Edouard Julien and Royce Lewis emerging into regulars, but was still solid in 80 games, logging a .255/.335/.454 slash with 14 homers.

Yamamoto requests meeting with Yankees

Date: Sunday, Dec.
</item 111>

<item 112>
Chicago Fire vs Inter Miami live score, result, updates, highlights from Lionel Messi in MLS match (Sporting News, 2023-10-04T23:33:00+00:00)
He had teammates streaking on goal.

11th min: Robert Taylor has Inter Miami's first shot on target of the match, which is a simple save for Chris Brady low and central.

Ted Lasso actor Brendan Hunt, a native of Chicago, is shown on the video board, which draws a hand from the crowd.

7th min: Chance, Chicago Fire! Gaston Gimenez fires over the crossbar! Great wrk by Fabian Herbers down the right sees the German cross to the middle where the
Fire have two attackers against just one defender. Yet Brian Gutierrez can't control the delivery, and while it falls to Gimenez, he's under pressure by the
time he gets a shot off, and it sizzles just inches over the woodwork.

5th min: This has been a sloppy start for both teams in midfield, with a lot of needless giveaways. Inter Miami have held most of the possession, but have
struggled with bad turnovers. The Chicago Fire haven't yet been able to take advantage.
</item 112>

<item 113>
Argentina vs Paraguay live score, result, updates, highlights from CONMEBOL World Cup qualifying (Sporting News, 2023-10-12T23:22:00+00:00)
🗣️ Daniel Garnero. pic.twitter.com/yj53M0oTWp — VarskySports (@VarskySports) October 11, 2023

45 mins to kickoff: This is a really big match for Lautaro Martinez. He's had an outstanding start to the Serie A season with Inter, scoring 11 goals in 10
matches, but since slumping in the World Cup, he's yet to recover his national team place.

With Lionel Messi reportedly set to come off the bench at halftime, he will have a short leash tonight with which to break his 11-match scoreless streak at the
international level. Time is running out for Lautaro to prove he is still a viable selection option for Lionel Scaloni.
</item 113>

<item 114>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
Inter Miami were in simply too big of a hole in the MLS playoff race, one which even Lionel Messi couldn’t drag them out of.

With two matches remaining in the season, Inter Miami have been officially eliminated from the MLS playoff race, with Supporters’ Shield winners FC Cincinnati
dealing the deathblow with a 1-0 victory at DRV PNK Stadium.

The match had every hallmark of what made Inter Miami a flawed side when Lionel Messi arrived. Inter Miami utterly dominated the first half, but could not find
the breakthrough, instead hitting the woodwork three separate times in the opening half-hour and four overall in the match. On the other end, Drake Callender
was nothing short of sensational in goal, but even his heroics were just not enough to stymie the electric counter-attack that FC Cincinnati possess.
</item 114>

<item 115>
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
</item 115>

<item 116>
MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (Sporting News, 2023-12-03T23:24:00+00:00)
Follow for any signings and trades from Nashville.

MLB Winter Meetings rumors, news, signings

Diamondbacks reportedly land Eduardo Rodriguez

Date: Wednesday, Dec. 6

Source: Jeff Passan, ESPN

The reigning NL champions have landed one of the free agent market's top pitchers. Left-hander Eduardo Rodriguez has reportedly agreed to a four-year contract
with Arizona worth around $20 million per year, according to ESPN's Jeff Passan. The deal is still pending a physical, per Passan's report.

A season ago, Rodriguez posted a career-low 3.30 ERA across 152.2 innings with the Tigers, and pitched to a 3.66 FIP. He decided to opt out of his deal with
Detroit to test the free-agent market.

Juan Soto reportedly traded to Yankees

Date: Wednesday, Dec. 6

Source: Joel Sherman, New York Post

The biggest star on the trade market has reportedly been traded.
</item 116>

<item 117>
Champions League permutations, scenarios: What teams need to qualify from groups for 2023/24 Round of 16 stage (Sporting News, 2023-12-12T21:28:00+00:00)
3 Inter Milan 1-0 Benfica Oct. 24 Inter Milan 2-1 RB Salzburg Oct. 24 Benfica 0-1 Real Sociedad Nov. 8 Real Sociedad 3-1 Benfica Nov. 8 RB Salzburg 0-1 Inter
Milan Nov. 29 Benfica 3-3 Inter Milan Nov. 29 Real Sociedad 0-0 RB Salzburg Dec. 12 RB Salzburg 1-3 Benfica Dec. 12 Inter Milan 0-0 Real Sociedad

Group E

Team GP W D L GD P 1. Atletico (Q) 6 4 2 0 +11 14 2. Lazio (Q) 6 3 1 2 0 10 3. Feyenoord 6 2 0 4 -1 6 4.
</item 117>

<item 118>
Inter Miami season tickets: Lionel Messi demand causes 2024 prices soar to most expensive in world (Sporting News, 2023-10-04T22:12:56+00:00)
The most expensive premium packages at Inter Miami in 2024, which will run supporters over $45,000, dwarf any of the most luxurious tickets in the Premier
League. The most expensive season ticket in the EPL can be found at Fulham, where the Craven Cottage luxury booths are valued at $3,620. Barcelona's most
expensive season ticket is $1,826 for the full year.

The National Football League (NFL), the most popular sport in the United States by a massive margin, boasted an average ticket price of $112 in 2022, while the
average NBA ticket price was $94 that year.

These prices also dwarf many other clubs in Major League Soccer. Orlando City SC, one of Inter Miami's chief in-state rivals, have their cheapest season ticket
available for just $324 in 2024, over half the cost of any Inter Miami season ticket, while their most expensive premium ticket costs $2,898.
</item 118>

<item 119>
MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (Sporting News, 2023-12-03T23:24:00+00:00)
6

Source: Jon Heyman, New York Post

Corbin Burnes has been named as one of the top trade candidates in the offseason, and it's looking increasingly plausible he might be dealt. NY Post's Jon
Heyman reported one rival believes there's "a decent chance" Burnes is traded this winter. The 2021 NL Cy Young winner is a free agent after the 2024 season,
and could be one of the most expensive pitchers to sign.

Marlins 'listening' to offers on young pitchers

Date: Wednesday, Dec. 6

Source: Jon Heyman, New York Post

Miami made a run to the postseason last year on the strength of its young pitching. And there's a chance the Marlins might now look to part with some of that
depth to improve other areas of need.
</item 119>

<item 120>
MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (Sporting News, 2023-12-03T23:24:00+00:00)
Wade Miley back with Brewers on 1-year deal

Date: Monday, Dec. 4

Source: Ken Rosenthal, The Athletic and Jesse Rogers, ESPN

Amid a turbulent offseason, the Brewers will keep one piece of their rotation intact as Wade Miley has agreed to return on a one-year deal for 2024 with a
mutual option for 2025, per Rosenthal. According to Rogers, Miley will make a base salary of $7 million next season and the option is for $12 million with a
$1.5 million buyout.

The 37-year-old lefty started 23 games for Milwaukee last year, gong 9-4 with a 3.14 ERA.

Braves are reportedly 'engaged' with Shohei Ohtani's camp

Date: Monday, Dec.
</item 120>

<item 121>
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
</item 121>

<item 122>
Michigan conquers Ohio State again, but the story is far from over for 2023 Wolverines (Sporting News, 2023-11-25T23:20:56+00:00)
It will continue at least into the Big Ten championship game against No. 17 Iowa. You know that off-the-field story by now. That is the one where this team
continues to overcome obstacles – self-inflicted and otherwise. The on-field story is a withering march through the Big Ten toward a third straight College
Football Playoff berth.

It could have ended with Ohio State. Jim Harbaugh's three-game suspension from the Big Ten as a result of the illegal in-person scouting and sign-stealing
operation dominated headlines more than the Wolverines dominated opponents in the second half of the season. Ohio State had not lost three in a row to Michigan
since 1995-97.

The Buckeyes were due, right?

Michigan acting coach Sherrone Moore had other plans. He beat Ohio State coach Ryan Day. Cornerback Will Johnson set the tone by intercepting Ohio State
quarterback Kyle McCord with 7:32 left in the first quarter.
</item 122>

<item 123>
Inter Miami season tickets: Lionel Messi demand causes 2024 prices soar to most expensive in world (Sporting News, 2023-10-04T22:12:56+00:00)
Still, Ryan's follow-up indicated that his error quote was doubled in price over the actual cost, which still leaves his seats increasing from around $6,800 to
a whopping $15,300 for two seats, an increase of 125% year-on-year.
</item 123>

<item 124>
Inter Miami friendly matches for 2024 preseason: Lionel Messi to play Newell's Old Boys, China tour cancelled (Sporting News, 2023-11-30T21:41:00+00:00)
"From the very beginning we set out to be a global club at Inter Miami. This is a wonderful opportunity to do just that; we hope to enthuse and inspire new
Inter Miami fans in Hong Kong and across Asia who share our passion for fútbol."

“Hong Kong is a beautiful city with a great sports scene,” added Inter Miami CF Co-Owner, David Beckham. “Throughout my career, I have spent a lot of time in
Asia - I am so pleased to have the opportunity to bring Inter Miami to play our first international tour match in this fantastic city.”

Vissel Kobe to face Inter Miami in Tokyo

Following the match with Hong Kong, Inter Miami will head to Tokyo to take on J1 League champions Vissel Kobe.

The game will take place at the Japan National Stadium and feature a very special guest: Andres Iniesta.
</item 124>

<item 125>
European roundup: Bellingham helps Real Madrid go top while Bayern draw (The Guardian, 2023-09-30T21:17:47+00:00)
But Martínez opened the scoring in the 62nd minute when he collected Marcus Thuram’s low cross and chipped a finish over Guillermo Ochoa.

skip past newsletter promotion Sign up to Soccer with Jonathan Wilson Free weekly newsletter Jonathan Wilson brings expert analysis on the biggest stories from
European soccer Privacy Notice: Newsletters may contain info about charities, online ads, and content funded by outside parties. For more information see our
Newsletters may contain info about charities, online ads, and content funded by outside parties. For more information see our Privacy Policy . We use Google
reCaptcha to protect our website and the Google Privacy Policy and Terms of Service apply. after newsletter promotion

The substitute Lautaro Martínez converts a penalty against Salernitana. Photograph: Massimo Pica/EPA

Three minutes later Mateusz Legowski’s apparent equaliser was disallowed due to an offside.
</item 125>

<item 126>
Prop Betting - What is a Prop Bet? (Sporting News, 2023-11-06T21:23:22+00:00)
Other prop bets can be focused on the team or even both teams.

See more: Super Bowl prop bets

MLB prop bets

MLB betting sites are no exception when it comes to offering prop bets. Like the other sports, MLB has prop bets focused primarily on individual players and
statistical achievements like home runs, RBI, and strikeouts.

You might bet on an over/under for strikeouts for a starting pitcher in a game or even the number of bases a hitter will reach.

NHL prop bets

NHL betting sites have all of the props you’d expect from one of the major North American sports leagues, such as player assists or a certain player scoring a
goal in a contest.

You will also find bets for shots on goal, team goals in a game, and which team will score first.

MLS prop bets

The demand for Major League Soccer betting has increased as the sport's popularity continues growing nationwide. Prop bets are just one of the many bet types
growing at sportsbooks to keep up with the demand.
</item 126>

<item 127>
Chicago Fire vs Inter Miami live score, result, updates, highlights from Lionel Messi in MLS match (Sporting News, 2023-10-04T23:33:00+00:00)
SHAQIRI 🎶 SHAQIRI 🎶



What a sequence from the @ChicagoFire to set up the opening goal against Inter Miami. pic.twitter.com/Snix7YI1CK — Major League Soccer (@MLS) October 5, 2023

47th min: Robert Taylor gives a loud grunt audible on the broadcast and is holding his shoulder after taking a relatively innocuous touch off his chest. He
looks to be ok after a few moments.

Kickoff: They're back under way at Soldier Field, but before kickoff Gerardo Martino gets a weird yellow card from the referee. He came straight out to the
center circle to discuss things with the official, and it appeared that he was chastised for how late Inter Miami returned to the pitch from the locker room.

Chicago head coach Frank Klopas tells the Apple TV+ broadcast that he wants his team to be "more calm on the ball." He acknowledges that they've had their
chances, but haven't taken them yet.
</item 127>

<item 128>
Chicago Fire vs Inter Miami live score, result, updates, highlights from Lionel Messi in MLS match (Sporting News, 2023-10-04T23:33:00+00:00)
OFF THE INSIDE OF THE POST AND OUT! So close to an opener!

An exceptional run from Georgios Koutsias sees the Greek take a shot on goal which deflects off the foot of Serhiy Kryvtsov and slowly rolls towards the net.
The deflection wrong-footed Drake Callender, but the ball agonizingly hits the inside of the woodwork and comes out, and Inter Miami clear.

35th min: The hosts have gained a foothold on this match, and have earned a few consecutive corners. Chicago screams for a penalty as the ball hits Serhiy
Kryvtsov in the arm, but VAR does not intervene as his arm was down in a natural position. Four straight corners go begging.

29th min: Kamal Miller makes an exquisite block on Brian Gutierrez who appeared to be in, and had an eye for a shot to the far post. That was nearly a big
chance for the hosts.
</item 128>

<item 129>
Yankees Gear Up for 2024 Season After Horrendous Year, But Could Letting This Star Go Spell Another Big Mistake? (Essentially Sports, 2023-10-10T22:30:19+00:00)
Also, given he is currently in arbitration with the Yankees, it adds to his trade chances. The reason is that the team won’t want to lose the opportunity to
cash in some money from his trade. The decision appears promising as the team seeks a shift, but the data tells a different story. Gleyber Torres’s Exit Becomes
the Talk of the Town as the Yankees Look for a Rebuild The New York Yankees have been in the news since the league stage ended. First, because of the
possibility of a third-party audit, which was later shunted out. Later, the comments from Aaron Judge brought a lot of attention to the workings of the team,
conflicts, and divisions between the core four. Now it’s the assumptions of changes with the idea of cutting down the $300 million budget for the next season.
One name that is making the rounds for an exit is Gleyber Torres.
</item 129>

<item 130>
Inter Miami friendly matches for 2024 preseason: Lionel Messi to play Newell's Old Boys, China tour cancelled (Sporting News, 2023-11-30T21:41:00+00:00)
The team from Argentina hold a special place in the heart of Messi and Martino. Not only are both men from the city of Rosario, where Newell's are based, but
Messi developed at the club's youth academy and Martino played more than 400 senior games for the club before becoming head coach in 2012.

"I am delighted to welcome my beloved Newell's to our home here in Miami. It will be a special match due to everything Newell's Old Boys means to me," said the
Inter Miami coach. "It will also be a good opportunity to prepare for what will surely be an exciting season."

Messi signed for Barcelona after spending six years as a youth player at Newell's, during which time he reportedly scored 234 goals.

Will Inter Miami face River Plate in Dallas?

In late November, it was reported that Inter Miami have arranged to contest a friendly against Argentine giants River Plate in Dallas, Texas in late January.
</item 130>

<item 131>
Top 25 MLB offseason trade candidates (Yardbarker, 2023-11-13T23:16:32+00:00)
Bieber, one year from free agency with a projected $12.2M salary, could be next.

Cleveland has the likes of Tanner Bibee, Gavin Williams, Logan Allen, Triston McKenzie and Cal Quantrill (himself a potential trade candidate) as rotation
options. While Bieber is no longer a Cy Young caliber pitcher, he turned in a 3.80 ERA with a below-average but serviceable 20.1% strikeout rate over 21 starts
this past season.

Bieber lost a good chunk of the second half to elbow inflammation but returned to make two appearances in late September.

5. Tyler Glasnow, SP, Rays

The Rays signed Glasnow to an extension in August 2022 when he was completing his rehab from Tommy John surgery. The big right-hander is set to make $25M next
season, the largest single-year salary in franchise history.

That naturally leads to questions about whether the Rays are prepared to meet that figure, particularly in an offseason where they have a loaded arbitration
class.
</item 131>

<item 132>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
How to watch Inter Miami vs FC Cincinnati

MORE: Watch Premier League matches live with Fubo in USA

TV channel Streaming Global — Apple TV+ (MLS Season Pass)

Inter Miami vs FC Cincinnati betting odds & lines

In Canada, bet MLS at Sports Interaction: See the latest odds for Inter Miami vs FC Cincinnati here
</item 132>

<item 133>
Michigan sign-stealing scandal news: Latest updates on possible Jim Harbaugh suspension from NCAA cheating investigation (Sporting News,
2023-11-06T23:58:04+00:00)
— Pete Thamel (@PeteThamel) November 9, 2023

Big Ten commissioner to miss College Football Playoff meeting Thursday

Tony Pettiti is set to be absent from the College Football Playoff meeting set to take place in Dallas on Thursday. That leads to further speculation that
punishment could be coming soon in Michigan's sign-stealing scandal.

Big Ten commish Tony Petitti will NOT be in Dallas for today’s @CFBPlayoff meeting. — Heather Dinich (@CFBHeather) November 9, 2023

Wednesday, Nov. 8

Ohio State denies having shared Michigan's play signals with Purdue

Ohio State coach Ryan Day was asked about the allegations that Ohio State had given information about Michigan's signs to Purdue before the Big Ten championship
game in 2022. He denied them forthright.

“I can tell you this right now that nobody here did any of that,” Day said, per the Columbus Dispatch.
</item 133>

<item 134>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
Important midfielder Gregore, who has missed most of the season with a foot injury, is back in training and should return to the field at some point, although
when is not known. Defender Tomas Aviles is back from suspension and starts in the three center-back system.

Inter Miami starting lineup (5-3-2): Callender (GK) — Yedlin, Aviles, Kryvtsov, Miller, Allen — Ruiz, Busquets, Cremaschi — Farias, Martinez.

Inter Miami subs (12): Dos Santos (GK), Sailor, Taylor, Mota, Arroyo, Ulloa, Robinson, Messi, Stefanelli.

Defender Alvas Powell is suspended for the match after being sent off against the New York Red Bulls last time out, with Santiago Arias stepping in at
right-back.
</item 134>

<item 135>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
There isn’t a Josh Allen on the Giants or Vikings.

Minnesota in particular finds itself in an interesting spot, with Kirk Cousins approaching free agency and playing well enough, most likely, to keep the Vikings
from climbing too high in the draft order.

Advertisement

“They already gave a contract to (tight end) T.J. Hockenson, and they are going to give one to (receiver) Justin Jefferson,” an exec said. “Now, what? Are you
going into the rookie pool and taking the fourth-best quarterback in the draft? You can look like Atlanta with (Desmond) Ridder pretty quick.”

6. Two-minute drill: There were already many ways to win a game before the Dolphins invented another one.

The Dolphins were one of 223 teams since 2000 to be favored by at least 13.5 points in a regular-season or playoff game. Seventeen of those 223 teams fell
behind by 14 or more. Six of the 17 won anyway.
</item 135>

<item 136>
Champions League permutations, scenarios: What teams need to qualify from groups for 2023/24 Round of 16 stage (Sporting News, 2023-12-12T21:28:00+00:00)
29 Arsenal 6-0 Lens Dec. 12 Lens 2-1 Sevilla Dec. 12 PSV 1-1 Arsenal

Group C

Team GP W D L GD P Real Madrid (Q) 6 6 0 0 +9 18 Napoli (Q) 6 3 1 2 1 10 Braga 6 1 1 4 -6 4 Union Berlin 6 0 2 4 -4 2

Real Madrid, the 14-time European champions, completed six-wins out of six with a topsy-turvy 3-2 win away to Union Berlin

MORE: Jude Bellingham's incredible stats for Real Madrid this season

That result ruled the Bundesliga side out of the Europa League, a spot Braga claim as consolation after Napoli snuffed out their slim hopes of second place with
a 2-0 win at the Diego Armando Maradona.

Results

Date Fixture/Result Sept.
</item 136>

<item 137>
Champions League permutations, scenarios: What teams need to qualify from groups for 2023/24 Round of 16 stage (Sporting News, 2023-12-12T21:28:00+00:00)
The UEFA Champions League has reached the end of its group stage, with 16 precious places in the first knockout round now claimed.

Manchester City are looking to go back-to-back after their triumph in last season's Champions League, potentially becoming the first English club since
Nottingham Forest in 1980 to successfully defend the trophy.

The likes of Bayern Munich, Real Madrid and Barcelona have also enjoyed strong group-stage campaigns and will surely be in the mix towards the sharp end of the
competition. Atletico Madrid and Real Sociedad will complete the Spanish contingent in the next round.

Manchester United and Newcastle United will play no further part in Europe, though, having been eliminated by finishing bottom of their groups. Paris
Saint-Germain will be in the Round of 16, though.

The Sporting News reviews the group stage ahead of its final match night and examines what teams from each group need to qualify for the Round of 16.
</item 137>

<item 138>
Watch Argentina vs Paraguay live stream, TV channel, lineups, betting odds for World Cup qualifying match (Sporting News, 2023-10-12T21:11:00+00:00)
Argentina continue their start to CONMEBOL 2026 World Cup qualifying with a home date against Paraguay, the first of two qualifiers for the world champions in
this international break.

Lionel Messi has been dealing with fitness concerns the past few weeks, missing significant time for his club Inter Miami, but he is on the roster and expected
to play a part for the national team. According to a report from Argentina, Messi will not start tonight's match, but he is likely to play much or all of the
second half.

He is helping to usher in a youth movement up front for Argentina, with Julian Alvarez and Alejandro Garnacho considered the future of the forward line. With
Angel Di Maria not fit for duty this month, that will be even more in the spotlight here and in the follow-up in Peru.

Paraguay were not close to qualifying for the last World Cup, unable to reach a FIFA tournament since 2010.
</item 138>

<item 139>
MLB free agency tracker: Live updates on news, rumors, signings and trades after 2023 Winter Meetings (Sporting News, 2023-12-23T23:54:00+00:00)
Yamamoto requests meeting with Yankees

Date: Sunday, Dec. 17

Source: Jon Heyman, New York Post

Yamamoto has been making the rounds with MLB teams, and per Heyman, he reportedly asked to meet with the Yankees for a second time. The meeting with New York
comes a day after he met with the Mets at team owner Steve Cohen's Connecticut home.

Lourdes Gurriel Jr. re-signs with Diamondbacks

Date: Sunday, Dec. 17

Source: Ken Rosenthal, The Athletic and ESPN's Jeff Passan

The Diamondbacks acquired Lourdes Gurriel Jr. last offseason in a trade involving Daulton Varsho and Gabriel Moreno. And after helping Arizona get to the World
Series, Gurriel is ready to come back to Arizona. The Athletic's Ken Rosenthal reported Gurriel has re-signed a contract with the Diamondbacks.
</item 139>

<item 140>
Chicago Fire vs Inter Miami live score, result, updates, highlights from Lionel Messi in MLS match (Sporting News, 2023-10-04T23:33:00+00:00)
Koutsias (Przybylko, 69').

Inter Miami (4-3-3, right to left): 1. Callender (GK) — 2. Yedlin, 27. Kryvtsov, 31. Miller, 32. Allen — 3. Arroyo (J. Mota, 67'), 5. Busquets, 30. Cremaschi —
16. Taylor (Stefanelli, 67'), 17. Martinez, 11. Farias.

Chicago Fire vs. Inter Miami live updates, highlights, commentary

FULLTIME: Chicago Fire 4-1 Inter Miami

Xherdan Shaqiri has underwhelmed for much of the year, but on the biggest stage when the Chicago Fire needed him the most, he rose to the occasion with a brace
in a big win.
</item 140>

<item 141>
Chicago Fire vs Inter Miami live score, result, updates, highlights from Lionel Messi in MLS match (Sporting News, 2023-10-04T23:33:00+00:00)
He acknowledges that they've had their chances, but haven't taken them yet.

HALFTIME: Chicago Fire 0-0 Inter Miami

No score at the break. The Chicago Fire had the better chances, but neither side really took a firm hold of the match for an extended period of time.

"We have to play further forward, we played side to side too much," Inter Miami head coach Gerardo Martino told the Apple TV+ broadcast as he headed into the
locker room. There's a lot riding on these next 45 minutes.

HT: Fairly dull first half for Miami.



Not too much going forward, too sideways.



Desperately need some combination play in the final third.



Expect some attacking changes in the second half.
</item 141>

<item 142>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
Inter Miami fans chant "Mess, Messi" as they have a free kick! pic.twitter.com/VkyvULPUHp — Mundo Albiceleste ⭐🌟⭐🇦🇷 (@MundoAlbicelest) October 8, 2023

24th min: Chance, Inter Miami! THEY'VE HIT THE WOODWORK AGAIN! Benja Cremaschi is fed through on a one-two with Josef Martinez, and with the outside of his
right foot, he bends it around Matt Miazga but clatters the near post. The THIRD time Inter Miami have hit the bar in under a half-hour! How unlucky??

22nd min: Chance, Inter Miami! Inter Miami hit the woodwork again! Josef Martinez, who has been electric so far, rips a shot from a tight angle about 15 yards
out, and while it beats Roman Celentano, it also clatters the far post and deflects out!
</item 142>

<item 143>
How U.S. Women’s Soccer Team Lured Emma Hayes Away From Chelsea (The New York Times, 2023-11-15T21:40:47+00:00)
Soccer’s planned combined headquarters and national training facility in Georgia. As of yet, there’s no targeted date set for the move.

Hayes, too, will benefit in ways other than compensation and prestige. She spoke to reporters about looking forward to spending more time with her five-year-old
son, Harry. She has never been to one of his sports days, picked him up from school or taken him to an after-school club and she wants to do that.

The main visible wrinkle in the process was Chelsea’s surprise move of announcing Hayes’ departure on Saturday, Nov. 4. With the contract not yet finalized and
U.S. Soccer board approval still needed, Chelsea issued their statement at 11 a.m. ET in the U.S. in which it noted she would leave at the end of the season “to
pursue a new opportunity outside of the WSL and club football.” The club feared that the news was starting to leak and wanted to share the news on its own.
</item 143>

<item 144>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
That's nice and all, but the best way to appreciate the fans would be to not price out the loyal supporters from season tickets next year. Instead, Inter Miami
has jacked 2024 membership rates to put the club amongst some of the most expensive tickets in not just MLS, but the world.

While there will certainly be folks who can afford those high-demand tickets, many of those individuals won't be the same fans who have supported the club from
its inception in 2020. This means Inter Miami have chosen to secure maximum profit at the expense of its fanbase, and a high turnover amongst the regular
in-person support from this season to next is likely.
</item 144>

<item 145>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
65th min: Chance, FC Cincinnati! Inter Miami have hit the post three times, but now it's FC Cincinnati who have struck the woodwork! Brandon Vazquez gets his
head to a corner but it comes off the post.

64th min: Inter Miami have to remain wary of the vicious FC Cincinnati counter-attack, and here a lovely Luciano Acosta switch laterally across the top of the
penalty area finds Alvaro Barreal in space, but his hit is blocked.

Pat Noonan makes his second change of the match, bringing Yuya Kubo on for Junior Moreno in midfield.

58th min: Lionel Messi's influence has been immediate, and he earns a dangerous free-kick just outside the penalty area, well within his range. Messi appears to
be struggling to get good footing on this field, but it's the shirt pull from Miazga which brings him down.

Messi takes it but puts it way over the crossbar. A bit rusty?
</item 145>

<item 146>
Champions League permutations, scenarios: What teams need to qualify from groups for 2023/24 Round of 16 stage (Sporting News, 2023-12-12T21:28:00+00:00)
7 Shakhtar Donetsk 1-0 Barcelona Nov. 7 Porto 2-0 Antwerp Nov. 28 Shakhtar Donetsk 1-0 Antwerp Nov. 28 Barcelona 2-1 Porto Dec. 13 Antwerp 3-2 Barcelona Dec. 13
Porto 5-3 Shakhtar Donetsk

Champions League Round of 16 lineup: Which teams have qualified?

The following teams are qualified for the Champions League Round of 16:

Bayern Munich, Real Madrid, Real Sociedad, Inter Milan, Manchester City, RB Leipzig, Atletico Madrid, Lazio, Borussia Dortmund, Barcelona, Arsenal, PSV, PSG,
Porto, Copenhagen, Napoli

When is the Champions League Round of 16 draw?

The draw for the Round of 16 will be made in Nyon, Switzerland at UEFA's headquarters on Monday, December 18, 2023 at 12 noon CET (6 a.m. ET).
</item 146>

<item 147>
MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (Sporting News, 2023-12-03T23:24:00+00:00)
Juan Soto to Yankees 'close to being finalized'

Date: Wednesday, Dec. 6

Source: Jon Morosi, MLB Network

A trade between the Yankees and Padres for Soto is reportedly "close to being finalized," with right handers Michael King and Drew Thorpe expected to highlight
the return to San Diego. MLB Network's Jon Morosi reported the package will include at least two more players, neither of which will be Alex Verdugo.

Ohtani decision expected to be made before end of weekend

Date: Wednesday, Dec. 6

Source: Jon Morosi, MLB Network

MLB free agency remains largely on hold as teams wait for Ohtani to sign, and though it had at at point been reported he could sign during the winter meetings,
there appears to be a new timeline. MLB Network's Jon Morosi reported Ohtani is expected to make his pick before the end of the upcoming weekend. The winter
meetings end on Thursday.
</item 147>

<item 148>
Yankees Gear Up for 2024 Season After Horrendous Year, But Could Letting This Star Go Spell Another Big Mistake? (Essentially Sports, 2023-10-10T22:30:19+00:00)
The baseball season for the New York teams didn’t turn out to be their most successful one. Both the New York Mets and the New York Yankees failed to make it to
the playoffs and came under scrutiny as the highest spenders in the league. But the level of accounting has come higher for the 27-time winners because of the
highest expectations. The management has comprehended the situation and is actively seeking to make changes for the 2024 season. Be it trimming the squad and
releasing a few players, including superstar Gleyber Torres, they look to bring about changes. But given that they are already short on options, it brings up
the question: Is the move justified?

America’s Favorite Video Today

Although it was a decent season for the second baseman, the lack of consistency brought Torres under scrutiny for changes for the upcoming season. Also, given
he is currently in arbitration with the Yankees, it adds to his trade chances.
</item 148>

<item 149>
Yankees Gear Up for 2024 Season After Horrendous Year, But Could Letting This Star Go Spell Another Big Mistake? (Essentially Sports, 2023-10-10T22:30:19+00:00)
It will include the shift of Oswaldo Peraza from third baseman to second. However, Peraza could not do well this season, even after all the positives. His
involvement in unique positions could be a risk for the team.

ADVERTISEMENT Article continues below this ad

Moreover, free agents Whit Merrifield and Adam Frazier have not done well. Given that the Yankees finished second last in total hits and had over 1400
strikeouts, losing a player with the best record in both parameters will not be ideal. Notably, Torres has a 14.6% strikeout rate, with only a handful of
players recording a lower rate. He also covered a lot of bases this season to finish second to Judge. All these factors make him a player that the Yankees
should keep as they look for a change in 2024.

ADVERTISEMENT Article continues below this ad

not in the best shape, losing Torres could haunt the Yankees further.
</item 149>

<item 150>
Yankees Gear Up for 2024 Season After Horrendous Year, But Could Letting This Star Go Spell Another Big Mistake? (Essentially Sports, 2023-10-10T22:30:19+00:00)
It will be interesting to see how the most successful team approaches this. Will they be able to find genuine replacements on the market? Only time will tell.
His trading is not worth it for the Yankees, which will further reduce the options in the outfield. With rookies and the farm not compensating for the demand,
it would be a big ask for them to fulfill. With Jasson Dominguez Anthony Rizzo , and DJ LeMahieu

Watch the Story: Ranking the New York Yankees Biggest World Series Failures
</item 150>

<item 151>
MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (Sporting News, 2023-12-03T23:24:00+00:00)
Who will hand him that contract has been much more of a mystery. Little has been leaked about the top suitors for Ohtani beyond the usual suspects. Passan
reported that at least three teams initially believed to be in the running — the Mets, Rangers and Red Sox — are believed to be out now. The teams most likely
to still be in the mix are the Dodgers, Cubs, Blue Jays and Angels, with the Giants' status in the race for Ohtani unknown.

Star players could be traded

Date: Friday, Dec. 1

Source: Jeff Passan, ESPN

The free agency pool outside of Ohtani, Cody Bellinger, Blake Snell and Yoshinobu Yamamoto is a bit lacking in star power, but the trade market could ensure
several big-name players are on the move this offseason.
</item 151>

<item 152>
MLB free agency tracker: Live updates on news, rumors, signings and trades after 2023 Winter Meetings (Sporting News, 2023-12-23T23:54:00+00:00)
The deal includes an additional $800,000 in incentives.

Tellez hit 35 home runs as a centerpiece of the Brewers' lineup in 2022, but he took a significant step back in 2023 after starting the season on a roll.
Between first base and the DH role, however, the Pirates figure to give Tellez near-everyday playing time in hopes his power bat finds its form.

Giants, Jung-Hoo Lee agree to six-year deal

Date: Tuesday, Dec. 12

Source: Jon Heyman, New York Post

The Giants have struggled to land big-name free agents over the last two offseasons, but they reeled in a pretty significant fish on Tuesday by inking Korean
outfielder Jung-Hoo Lee to a six-year, $113M contract. Lee can opt out after 2027.

Lee is just 25 and was an on-base machine in Korea, batting .340 in his KBO career.
</item 152>

<item 153>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
Inter Miami's home field advantage tonight will be significantly hampered.

Not sure how much can be appreciated via the photo, but La Familia — Inter Miami’s supporters’ groups — are mostly sitting here before kickoff.



No drums, chanting, or enthusiasm in what is a protest to the increased price of season tickets for 2024.#InterMiamiCF #Messi𓃵 pic.twitter.com/YaP4ivlX0P —
Franco Panizo (@FrancoPanizo) October 7, 2023

15 mins to kickoff: Interestingly, while tonight's match should kick off without any negative attention, it seems the club just managed to get off the ground
without a hitch. According to Michelle Kaufman of the Miami Herald, the supporter groups had planned a protest regarding 2024 season ticket prices, but the club
offered to meet with them this coming week so they called it off until that can take place.

A reminder, this match officially kicks off at 7:39 p.m.
</item 153>

<item 154>
What USMNT can expect from Julian Nagelsmann, Germany in first match for new manager (Sporting News, 2023-10-06T20:56:33+00:00)
6, especially as Ilkay Gundogan enters the twilight of his career. The new boss will also want to raise Kimmich's level of play back to old heights, as the
ever-present Bayern star has seen his level drop in recent years for both club and country but remains a special talent.

Germany criticized for travel schedule vs USA, Mexico

The DFB has taken significant flak from the German press for their travel to North America to play the United States and Mexico.

There's likely some form of superiority complex involved, with those following the German national team surely miffed that a European giant is traveling across
the globe to meet CONCACAF sides with far thinner World Cup resumes. However, a closer look at their travel schedule does invite some questions as to how
they've made use of the international break.

Most notably, the Germany squad will return to Europe just a single day prior to Borussia Dortmund's first match out of the break, which sees BVB play Werder
Bremen on Friday, October 20.
</item 154>

<item 155>
Chicago Fire vs Inter Miami live score, result, updates, highlights from Lionel Messi in MLS match (Sporting News, 2023-10-04T23:33:00+00:00)
Robert Taylor's cheeky backheel gets the ball to Facundo Farias, but his shot is blocked. It's all sauce from the visitors right now, and Chicago are under
siege.

59th min: Chance, Inter Miami! BENJA CREMASCHI PUTS A GOLDEN OPPORTUNITY WIDE! Moments after Facundo Farias misses, Josef Martinez again unlocks the Chicago
Fire defense but with only the goalkeeper to beat, Cremaschi misses the target across the face of goal! He HAD to take the lead!

58th min: Chance, Inter Miami! Josef Martinez squares to Facundo Farias on the break, but the young Argentine misses wide left! That's a terrible miss with the
goal gaping! The chance was there, as he was free on goal!

55th min: Chicago coach Frank Klopas makes the first substitution, withdrawing Brian Gutierrez and bringing on Maren Haile-Selassie.
</item 155>

<item 156>
Inter Miami friendly matches for 2024 preseason: Lionel Messi to play Newell's Old Boys, China tour cancelled (Sporting News, 2023-11-30T21:41:00+00:00)
Inter Miami play NYCFC in Noche d'Or to replace China trip

With the club's elimination from 2023 MLS playoff contention, Lionel Messi is facing nearly a full month off from competitive fixtures before he takes the field
for Argentina against Uruguay and Brazil in CONMEBOL World Cup qualifying.

Likely with the sole intent of keeping Messi fit in that time off, and the added bonus of raking in significant cash, Inter Miami scheduled a two-match tour of
China in early November after their regular season concluded.

They were expected to visit two Chinese Super League sides, starting with a match against Qingdao Hainiu on November 5, followed by a game against Chengdu
Rongcheng three days later However, it was reported on October 30 the planned tour was off. Gaston Edu of TyC Sports reported the visit had been cancelled due
to "commercial and bureaucratic" reasons.

Inter Miami no va a viajar a China.
</item 156>

<item 157>
Chicago Fire vs Inter Miami live score, result, updates, highlights from Lionel Messi in MLS match (Sporting News, 2023-10-04T23:33:00+00:00)
@MiamiHerald @HeraldSports @InterMiamiCF #InterMiamiCF #Messi𓃵 #cf97 #MLS pic.twitter.com/hp8KHzkwNB — Michelle Kaufman (@kaufsports) October 4, 2023

2 hours to kickoff: Tata Martino has played his cards extremely close to his chest when it comes to the fitness of Lionel Messi. Each week we see how
tight-lipped the Inter Miami boss has been regarding Messi's injury.

Prior to tonight's match against the Chicago Fire, Martino was asked about the return of Jordi Alba, and he stated that there is a timeline in place for Alba's
return. When asked if there's a timeline for Messi's return, Martino refused to acknowledge if there is.

Tata Martino when I asked about Lionel Messi's return timeline:



"I understand your desire to know the exact timelines, but if I had the exact timelines I would share them.



"I just don't have them."
</item 157>

<item 158>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
MORE: Details on Lionel Messi's injury as he battles "fatigue" and a "scar tissue issue".

La idea es que Leo Messi vuelva a sumar minutos mañana cuando Inter Miami juegue contra Cincinnati. pic.twitter.com/ePNWHb4vSs — Gastón Edul (@gastonedul)
October 6, 2023

Inter Miami vs FC Cincinnati lineups & team news

There was a report that Lionel Messi could finally make his return from injury, and while it felt unlikely that Messi would start three days after missing out
entirely, he appears on the bench today and could be available for a second half appearance if required.

Jordi Alba remains sidelined with a hamstring injury, missing since his injury just minutes before Messi, and without a publicly known timeline for a return.
Also missing is striker Leonardo Campana who was absent from the midweek defeat to the Chicago Fire with a muscle injury, although Gerardo Martino described his
issue as "minor."
</item 158>

<item 159>
Watch Argentina vs Paraguay live stream, TV channel, lineups, betting odds for World Cup qualifying match (Sporting News, 2023-10-12T21:11:00+00:00)
SGT New Zealand Fri, Oct. 13 11 a.m. NZST

Argentina vs Paraguay starting lineups & team news

Argentina head coach Lionel Scaloni named a bloated 36-man squad for the matches against Paraguay and Peru this month, but Angel Di Maria, Paulo Dybala, and
Juan Foyth were forced to withdraw due to injury. Lisandro Martinez is also unavailable after having to undergo another foot operation.

Now that Inter Miami's playoff run is officially over, Argentina can feel a little better about deploying Lionel Messi at full 90-minute use despite his recent
fitness issues, knowing his club season is nearly over and he'll have months of rest upcoming. Messi missed the last match against Bolivia, and missed four
Inter Miami games after, but he returned for a half-hour of action in their final fixture before the international break. However, he doesn't start, but is
reportedly fit enough to come off the bench for most or all of the second half.
</item 159>

<item 160>
MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (Sporting News, 2023-12-03T23:24:00+00:00)
Roberts said Ohtani is "clearly" the Dodgers' top priority, adding that the team is confident the two-time MVP will pitch again. Roberts wasn't able to offer a
timeline for Ohtani's decision.

Pair of pitchers could be signed after Ohtani deal

Date: Tuesday, Dec. 5

Source: Jon Morosi, MLB Network

MLB is largely in a holding pattern as it awaits news on Ohtani. MLB Network's Jon Morosi reported the Rays could wind up trading Tyler Glasnow shortly after
Ohtani signs, listing the Cubs and Reds as top contenders for the ace. He also reported Yoshinobu Yamamoto could sign following Ohtani's deal, and that the Red
Sox have him among their top priorities.

Cubs losing optimism in signing Ohtani

Date: Tuesday, Dec.
</item 160>

<item 161>
Champions League permutations, scenarios: What teams need to qualify from groups for 2023/24 Round of 16 stage (Sporting News, 2023-12-12T21:28:00+00:00)
Porto (Q) 6 3 0 2 +7 12 3. Shakhtar Donetsk 6 3 0 3 -2 9 4. Antwerp 6 1 0 5 -11 3

Barcelona's 2-1 home win over Porto sealed their place in the Round of 16 from Group H. They are joined by the Portuguese side, who beat Shakhtar Donetsk 5-3 in
a matchday-six thriller. Shakhtar take the Europa League spot.

Results

Date Fixture/Result Sept. 19 Barcelona 5-0 Antwerp Sept. 19 Shakhtar Donetsk 1-3 Porto Oct. 4 Antwerp 2-3 Shakhtar Donetsk Oct. 4 Porto 0-1 Barcelona Oct. 25
Barcelona 2-1 Shakhtar Donetsk Oct. 25 Antwerp 1-4 Porto Nov. 7 Shakhtar Donetsk 1-0 Barcelona Nov.
</item 161>

<item 162>
Chicago Fire vs Inter Miami live score, result, updates, highlights from Lionel Messi in MLS match (Sporting News, 2023-10-04T23:33:00+00:00)
Without Lionel Messi, Inter Miami have looked exceedingly mortal. They put in a 90-minute performance littered with individual mistakes, and the Chicago Fire
made them pay, winning 4-1 via braces from Xherdan Shaqiri and substitute Maren Haile-Selassie.

The result boosts Chicago’s postseason hopes significantly, moving them into a playoff position in the Eastern Conference standings.

Inter Miami’s playoff hopes, conversely, are now on life support, needing to win out in their final three games and get outside help. The club is winless in
four games with Messi out injured, and it has seen their chances at a postseason berth nearly evaporate.

Shaqiri’s brace was the biggest talking point for the hosts, as the former Liverpool midfielder has not always been at his best since joining MLS, but in front
of a record Chicago Fire crowd at Soldier Field, he rose to the occasion.

The Sporting News followed the Chicago Fire vs. Inter Miami match live, providing score updates, commentary and highlights as they happened.
</item 162>

<item 163>
USA squad for October friendlies 2023: USMNT roster for friendly matches vs Germany, Ghana (Sporting News, 2023-10-04T22:42:00+00:00)
Gregg Berhalter and the U.S. men's national team continue their preparations for the 2024 Copa America and 2026 FIFA World Cup with friendlies against Germany
and Ghana this month.

First, the U.S. will take on Germany in Hartford, Connecticut on October 14. The 15th-ranked Germans are under new management, so the USMNT will serve as the
debut match for new head coach Julian Nagelsmann, the 36-year-old who has been out of a job since departing Bayern Munich back in March.

Most European countries are busy with Euro 2024 qualifying, but the Germans are hosting the tournament and therefore qualify automatically, opening up their
schedule for this friendly match.

Then, on October 17, the U.S. will travel to GEODIS Park in Nashville, Tennessee for a friendly against Ghana. The two nations have a deep history of
contentious matchups, including in three consecutive World Cup tournaments in 2006, 2010, and 2014.
</item 163>

<item 164>
What USMNT can expect from Julian Nagelsmann, Germany in first match for new manager (Sporting News, 2023-10-06T20:56:33+00:00)
German national team squad for USA, Mexico friendlies

Pos Player Club Caps Goals GK Oliver Baumann Hoffenheim 0 0 GK Bernd Leno Fulham (ENG) 9 0 GK Marc-Andre ter Stegen Barcelona (SPA) 36 0 GK Kevin Trapp
Eintracht Frankfurt 7 0 DEF Robin Gosens Union Berlin 18 2 DEF Mats Hummels Borussia Dortmund 76 5 DEF David Raum RB Leipzig 18 0 DEF Antonio Rudiger Real
Madrid 62 2 DEF Niklas Sule Borussia Dortmund 47 1 DEF Jonathan Tah Bayer Leverkusen 17 0 DEF Malick Thiaw AC Milan (ITA) 2 0 MID Robert Andrich Bayer
Leverkusen 0 0 MID Julian Brandt Borussia Dortmund 44 3 MID Chris Fuhrich VfB Stuttgart 0 0 MID Leon Goretzka Bayern Munich 53 14 MID Pascal Gross Brighton
(ENG) 2 0 MID Ilkay Gundogan Barcelona
</item 164>

<item 165>
How U.S. Women’s Soccer Team Lured Emma Hayes Away From Chelsea (The New York Times, 2023-11-15T21:40:47+00:00)
“Of course, I’m disappointed to hear things being said in the press. I want to make sure I maintain my own professionalism in everything I do.”

Advertisement

U.S Soccer’s annual financial reports reveal the salaries of their head coaches and other executives. While Berhalter received a new contract this year, his
previous deal that ran from April 2021 to March 2022, earned him $1.6 million, including $300,000 in bonuses. During that same time, Andonovski earned $446,495,
of which only $50,000 was bonus money. With Hayes expected to earn close to $2 million per year in her deal, this will likely create a knock-on effect for other
international women’s coaches negotiating their next contracts.

U.S. Soccer’s rollout of their new head coach has not been an easy one for the federation’s communications staff, considering that Hayes is essentially
unavailable for any formal ceremonies or media appearances until her time with Chelsea is complete.
</item 165>

<item 166>
MLB free agency tracker: Live updates on news, rumors, signings and trades after 2023 Winter Meetings (Sporting News, 2023-12-23T23:54:00+00:00)
Follow along below for the latest news.

MLB free agency tracker, live updates

Padres ink five-year deal with NPB star Matsui

Date: Saturday, Dec. 23

Source: ESPN's Jeff Passan

Another Japanese star is headed to the Sunshine State. Star reliever Yuki Matsui inked a five-year, $28 million deal to join the Friars on Saturday. Matsui was
one of NPB's best arms out the pen, starring for Tohoku Rakuten Golden Eagles for nearly a decade. He tallied up 236 saves over the course of his career,
posting a 2.40 ERA in 659.2 innings of work. The contract features opt-out clauses in Years 4 and 5, offering San Diego an out if Matsui deals with elbow
trouble.

Dodgers sign Yamamoto to $325 million contract

Date: Tuesday, Dec.
</item 166>

<item 167>
Argentina vs Paraguay live score, result, updates, highlights from CONMEBOL World Cup qualifying (Sporting News, 2023-10-12T23:22:00+00:00)
Y Julián es muy molesto. Corre y marca. Son dos grandes 9".



🗣️ Mario Kempes, en @TyCSports. pic.twitter.com/SIFzdIfrM9 — TR SPORTS ®️ (@trsports_) October 11, 2023

Argentina vs Paraguay starting lineups & team news

Argentina head coach Lionel Scaloni named a bloated 36-man squad for the matches against Paraguay and Peru this month, but Angel Di Maria, Paulo Dybala, and
Juan Foyth were forced to withdraw due to injury. Lisandro Martinez is also unavailable after having to undergo another foot operation.

Now that Inter Miami's playoff run is officially over, Argentina can feel a little better about deploying Lionel Messi at full 90-minute use despite his recent
fitness issues, knowing his club season is nearly over and he'll have months of rest upcoming.
</item 167>

<item 168>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
He's pressured while making a one-on-one run, and the delivery from the right flashes wide of the near post as he slides to meet it.

Both teams will believe they should be in front!

9' | Toto creates a chance early off the crossbar 😳🤯#MIAvCIN | 0-0 pic.twitter.com/aogoOmlhCU — Inter Miami CF (@InterMiamiCF) October 7, 2023

8th min: Inter Miami have held the attacking possession in the opening stage of the match, looking to break down FC Cincinnati early, but Matt Miazga holds firm
before he's fouled as Josef Martinez undercuts him in the air.

3rd min: An early free-kick for Inter Miami from about 35 yards away shaded way right, and with Lionel Messi on the bench, Noah Allen stands over the ball.
</item 168>

<item 169>
European roundup: Bellingham helps Real Madrid go top while Bayern draw (The Guardian, 2023-09-30T21:17:47+00:00)
We defended well, we knew they could cause damage with the ball, they are a team that plays good football, it was important to defend well and we did that.”

Lautaro Martínez came off the bench to score all four goals for Internazionale as they won 4-0 at Salernitana tto return to the top of Serie A.

The hosts kept Inter at bay for an hour but Martínez came on nine minutes after the break to bag four goals in 27 minutes.

“I scored four goals but the important thing is that Inter won,” the striker, who has scored nine goals in seven league games and is Serie A’s top scorer, told
Sky Sport Italia. “It was crucial. We lost a game at San Siro [to Sassuolo] that I don’t think we deserved but we conceded two goals from our errors, so we had
to win today.”

While Inter dominated the early stages, Salernitana found their footing and managed to control the tempo in a goalless first half.
</item 169>

<item 170>
Moneyline Betting - What is the Moneyline and How Does it Work? (Sporting News, 2023-11-01T21:25:48+00:00)
If you bet $100 on the Blackhawks and they pull off a win, you'd receive a profit of $120.

Moneyline odds in soccer

Soccer moneyline odds for an MLS match between the Seattle Sounders and Atlanta United might look like this:

Seattle Sounders: +110

+110 Draw: +230

+230 Atlanta United: +140

In this scenario, neither team is a clear favorite, but the Seattle Sounders have slightly better odds. If you bet $100 on the Sounders and they win, you'd earn
a profit of $110.

If you believe the match might end in a tie, you could place a bet on the "Draw" option. A $100 bet on a draw would result in a $230 profit if the match ends
tied.

Meanwhile, if you back Atlanta United with a $100 wager and they win, you'd secure a profit of $140.

Remember, in soccer, the possibility of a draw is a common outcome to bet on, which is different from many other major sports.
</item 170>

<item 171>
MLB free agency tracker: Live updates on news, rumors, signings and trades after 2023 Winter Meetings (Sporting News, 2023-12-23T23:54:00+00:00)
And he is clearly looking for a top-of-the-market contract. Rogers reported sources indicate Bellinger's agent, Scott Boras, is seeking a deal worth well over
$200 million for Bellinger, with one source saying he is "not budging."

Rogers went on to note that some believe the Cubs won't be a team willing to pay a player that type of money until he's 40 years old, while a team like the Blue
Jays might given their desperation to round out the roster.

Padres closing in on contract for Yuki Matsui

Date: Tuesday, Dec. 18

Source: Yuki Yamada, Sankei Sports

The Padres are nearing a deal for one of the top Japanese pitchers on the market. Per Sankei Sports' Yuki Yamada, the Padres are "close to signing" Rakuten
Golden Eagles' reliever Yuki Matsui to a deal.
</item 171>

<item 172>
Michigan sign-stealing scandal news: Latest updates on possible Jim Harbaugh suspension from NCAA cheating investigation (Sporting News,
2023-11-06T23:58:04+00:00)
Within it, the school warned Big Ten commissioner Tony Pettiti against levying "premature" disciplinary action against Jim Harbaugh and alleged that in-person
scouting and sign-stealing are commonplace across the NCAA.

"The conference should act cautiously when setting precedent given the reality that in-person scouting, collusion among opponents, and other questionable
practices may well be far more prevalent than believed," the letter read.

Michigan also included with the letter "two attached documents of Michigan's offensive and defensive signs allegedly stolen and shared by other Big Ten teams,"
per Yahoo Sports.

Conference awaits Michigan response

The Big Ten expects a formal response from Michigan to the notice of discipline by the end of the day Wednesday, ESPN's Pete Thamel reports. His colleague Adam
Rittenberg adds that a ruling is expected to come down Thursday.

Sources: The Big Ten expects a response from Michigan on the notice of discipline by the end of day on Wednesday. Don’t expect any ruling by the Big Ten on
Wednesday, as they are expected to take time to absorb Michigan’s response.
</item 172>

<item 173>
Inter Miami friendly matches for 2024 preseason: Lionel Messi to play Newell's Old Boys, China tour cancelled (Sporting News, 2023-11-30T21:41:00+00:00)
MORE: A full rundown of how each game in the Messi vs Ronaldo matchup has played out

Inter Miami to play El Salvador in January

Inter Miami's first confirmed friendly of the 2024 preseason will see the club travel to San Sebastian to take on the El Salvador national team on January 19.

The match does not fall under an official FIFA international window, meaning the national team will likely not feature any players from Europe or other leagues
currently in season.

"We look forward to facing the El Salvador national team in what will be a good first test for our squad against the best players from the country,” said Chief
Soccer Officer and Sporting Director Chris Henderson.

Ticketing and broadcast details will be available at a later date.

MORE: All the details regarding Lionel Messi's Inter Miami contract and salary

Inter Miami visit Hong Kong in February tour of Asia

The club announced in early December that Inter Miami would take a tour of Asia in early February as part of their 2024 preseason slate.
</item 173>

<item 174>
Chicago Fire vs Inter Miami live score, result, updates, highlights from Lionel Messi in MLS match (Sporting News, 2023-10-04T23:33:00+00:00)
PT

8:30 p.m. ET / 5:30 p.m. PT TV Channel: — None —

— None — Streaming: Apple TV+ (MLS Season Pass)

Chicago Fire vs. Inter Miami betting odds & lines

Inter Miami have been mired in a slump without Lionel Messi, and with the Argentine likely to miss out again today, the Herons are heavy underdogs on the road
at Chicago.

Goals are expected in this match as both sides have conceded in bunches for the most part this year.
</item 174>

<item 175>
Argentina vs Paraguay live score, result, updates, highlights from CONMEBOL World Cup qualifying (Sporting News, 2023-10-12T23:22:00+00:00)
Messi missed the last match against Bolivia, and missed four Inter Miami games after, but he returned for a half-hour of action in their final fixture before
the international break. However, he doesn't start, but is reportedly fit enough to come off the bench for most or all of the second half.

Nicolas Tagliafico started both matches in September, and while Marcos Acuna is back with the team following an injury, the former retains his starting spot.
Messi's club teammate Facundo Farias was also included on the roster but it'd be surprising if he saw the field.

Argentina starting lineup (4-3-3): E. Martinez (GK) — Molina, Romero, Otamendi, Tagliafico — De Paul, Mac Allister, E. Fernandez — J. Alvarez, L. Martinez, N.
Gonzalez.
</item 175>

<item 176>
Champions League permutations, scenarios: What teams need to qualify from groups for 2023/24 Round of 16 stage (Sporting News, 2023-12-12T21:28:00+00:00)
Benfica 6 1 1 4 -4 4 4. RB Salzburg 6 1 1 4 -4 4

Real Sociedad and Inter Milan dominated Group D and could not be separated as they shared a 0-0 draw at San Siro. That left the Basque side top of the pile on
goal difference.

Salzburg had their Europea League destiny in their own hands but crashed out as an Angel Di Maria-inspired Benfica ran out 3-1 winners in Austria. Roger
Schmidt's side progressed on goals scored, with Arthur Cabral's stoppage-time strike proving decisive

Results

Date Fixture/Result Sept. 20 Real Sociedad 1-1 Inter Milan Sept. 20 Benfica 0-2 RB Salzburg Oct. 3 RB Salzburg 0-2 Real Sociedad Oct. 3 Inter Milan 1-0 Benfica
Oct.
</item 176>

<item 177>
Chicago Fire vs Inter Miami live score, result, updates, highlights from Lionel Messi in MLS match (Sporting News, 2023-10-04T23:33:00+00:00)
The second-half sub comes in and bags a brace to make it a 3-1 @ChicagoFire lead against Inter Miami. pic.twitter.com/bgHZHCOm7M — Major League Soccer (@MLS)
October 5, 2023

62nd min: GOAL! CHICAGO FIRE! The substitute snatches back the lead, and Inter Miami are made to pay for their poor misses!

A sensational pass vertically from Fabian Herbers feeds through Maren Haile-Selassie, with Serhiy Kryvtsov completely failing to see the runner breeze by him.
The finish is cool and the hosts are in front.

What a pass from Fabian Herbers to set up Maren Haile-Selassie! 🔥@ChicagoFire take the lead. pic.twitter.com/wBRejPuAOd — Major League Soccer (@MLS) October 5,
2023

61st min: Inter Miami are going for the jugular now.
</item 177>

<item 178>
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
</item 178>

<item 179>
Shohei Ohtani rumors tracker: Latest news, updates on Dodgers, Cubs & more as free agency short list emerges (Sporting News, 2023-12-01T22:05:46+00:00)
The Giants are considered to be an unknown.

In addition to the teams, Passan also reported Ohtani is expecting a contract somewhere between $550 and $600 million, which would be the largest guaranteed
contract in North American sports.

Blue Jays could alter roster with Ohtani signing

Date: Nov. 30

Source: Jon Heyman, New York Post

The Blue Jays are one of the teams believed to still be among the strongest in the mix for Ohtani. The New York Post's Jon Heyman reported there could be some
changes if Ohtani signs with the Blue Jays, however, reporting that some rivals believe Bo Bichette and Vladimir Guerrero Jr. could hit the trade block if
Toronto lands the star.

Trading the two infielders might seem counterproductive to signing Ohtani in the first place. Those two would be the biggest supporting bats in the lineup
around Ohtani.
</item 179>

<item 180>
Top 25 MLB offseason trade candidates (Yardbarker, 2023-11-13T23:16:32+00:00)
Perhaps the offseason is a better time to consider moving India for a back-end starter.

The former Rookie of the Year is projected for a $3.7M salary and has three seasons of remaining arbitration control.

12. Eloy Jiménez, DH, White Sox

Jiménez no longer looks like a core piece for the White Sox. Various injuries have kept him off the field throughout his big league tenure. He only has two
seasons of 100+ games and hasn’t gotten to 500 plate appearances since his 2019 rookie year.

Jiménez was still an excellent hitter when healthy as recently as 2022, when he ran a .295/.358/.500 line over 84 games. His production fell this year, as he
posted a .272/.317/.441 slash with 18 homers over 489 trips to the dish.

That’s not especially imposing for a player who’s best suited at DH. Yet Jiménez has shown greater offensive upside that isn’t matched by many in this winter’s
free agent class.
</item 180>

<item 181>
MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (Sporting News, 2023-12-03T23:24:00+00:00)
It appears the team could be close to landing the biggest trade acquisition of the offseason. YES' Jack Curry reported the Yankees have "intensified efforts" to
trade for Soto and that a deal "is likely." He expects New York to deal four or five players.

Additionally, WFAN's Brandon Tierney reported YES was told by the team to prepare for a 2 p.m. ET emergency "Hot Stove Show" and that there is a chance the
Yankees complete the deal by lunch.

Orioles 'close to deal' with reliever Craig Kimbrel

Date: Wednesday, Dec. 6

Source: Ken Rosenthal, The Athletic and Joel Sherman, New York Post

The Orioles are said to be "close" to a deal with free agent and former Phillies closer Kimbrel, Rosenthal reported Wednesday morning.

Baltimore will be without All-Star closer Felix Bautista for the entire 2024 season after receiving Tommy John surgery in October.
</item 181>

<item 182>
Inter Miami friendly matches for 2024 preseason: Lionel Messi to play Newell's Old Boys, China tour cancelled (Sporting News, 2023-11-30T21:41:00+00:00)
The trip will see Inter Miami play a collection of top players from the Hong Kong First Division. The match will be played on February 4 at Hong Kong Stadium,
which seats approximately 40,000 fans, while the club will hold an open training session the day prior. Tickets go on sale December 15 on ticket exchange site
Klook.

While the match is the only one in Asia confirmed as of yet, Inter Miami's reference of the trip as a "tour of Asia" suggests more matches could be announced in
due time. It's notable that Inter Miami will indeed travel to Asia after their attempts to play matches in China back in November fell through.

"We're very excited to be visiting Hong Kong and indeed Asia for the very first time," explained Jorge Mas, Inter Miami CF Managing Owner. "From the very
beginning we set out to be a global club at Inter Miami.
</item 182>

<item 183>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
ET / 4:39 p.m. PT

Location: DRV PNK Stadium (Ft. Lauderdale, FL)

Referee: Rubiel Vazquez

Starting lineups:

Inter Miami (5-3-2, right to left): 1. Callender (GK) — 2. Yedlin (Taylor, 76'), 6. Aviles (Messi, 55'), 27. Kryvtsov, 31. Miller, 32. Allen — 41. Ruiz (Mota,
55'), 5. Busquets, 30. Cremaschi — 11. Farias, 17. Martinez (Stefanelli, 76').

FC Cincinnati (5-4-1, right to left): 18. Celentano (GK) — 13. Arias, 4. Hagglund, 21.
</item 183>

<item 184>
Argentina vs Paraguay live score, result, updates, highlights from CONMEBOL World Cup qualifying (Sporting News, 2023-10-12T23:22:00+00:00)
¡El Comandante! Ante la ausencia de Di María y de confirmarse la presencia de Messi en el banco de los suplentes, Nicolás Otamendi sería el capitán de
#Argentina 🇦🇷 en el duelo de esta noche contra #Paraguay 🇵🇾. pic.twitter.com/eMwOg5agu2 — ESPN Fútbol Argentina (@ESPNFutbolArg) October 12, 2023

1 hour 45 mins to kick: There was a rumor that Lionel Messi could be headed to Barcelona on loan to cover the gap left by Inter Miami's failure to qualify for
the MLS playoffs, but the rumor never made much sense, and it's been squashed on numerous fronts.

Inter Miami coach Gerardo Martino made light of the rumor in his post-match press conference over the weekend after defeat to FC Cincinnati left them
mathematically eliminated, saying that he'd only go to Spain "for fun."
</item 184>

<item 185>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
FC Cincinnati are otherwise light on availability concerns, with only a leg injury for Arquimides Ordonez and a long-term injury to young midfielder Stiven
Jimenez to worry about.

Talisman forward Luciano Acosta was partially rested midweek, coming off the bench to score the team's only goal against the Red Bulls in 32 minutes of play, so
he is ready to go as he chases the league's Golden Boot award. Also rested midweek was Alvaro Barreal who leads the team in minutes and also logged just 32 of
them on Wednesday.

FC Cincinnati starting lineup (5-3-2): Celentano (GK) — Arias, Hagglund, Miazga, Murphy, Barreal — Nwobodo, Acosta, Moreno — Vazquez, Santos.

FC Cincinnati subs (9): Kann (GK), Kubo, Mosquera, Angulo, Badji, Pinto, Halsey, Valenzuela, Boupendza.
</item 185>

<item 186>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
A reminder, this match officially kicks off at 7:39 p.m. ET so there will be a slight delay from the advertised 7:30 p.m. time.

Inter Miami fan news: the 5 supporters’ groups known as La Familia threatened to stage a protest this game re: ticket price hike for 2024, but team offered to
meet w/them next week, so protest off at least until next game. @MiamiHerald @HeraldSports @InterMiamiCF #InterMiamiCF — Michelle Kaufman (@kaufsports) October
7, 2023

30 mins to kickoff: Lionel Messi's availability for Inter Miami is a welcome sight for the club, as they take the field today with their backs against the wall.
Inter Miami must win tonight to ensure they remain alive in the playoff race. A draw or a loss, however, would see them vulnerable to outside results.
</item 186>

<item 187>
Champions League permutations, scenarios: What teams need to qualify from groups for 2023/24 Round of 16 stage (Sporting News, 2023-12-12T21:28:00+00:00)
Results

Date Fixture/Result Sept. 20 Real Madrid 1-0 Union Berlin Sept. 20 Braga 1-2 Napoli Oct. 3 Union Berlin 2-3 Braga Oct. 3 Napoli 2-3 Real Madrid Oct. 24 Braga
1-2 Real Madrid Oct. 24 Union Berlin 0-1 Napoli Nov. 8 Napoli 1-1 Union Berlin Nov. 8 Real Madrid 3-0 Braga Nov. 29 Real Madrid 4-2 Napoli Nov. 29 Braga 1-1
Union Berlin Dec. 12 Napoli 2-0 Braga Dec. 12 Union Berlin 2-3 Real Madrid

Group D

Team GP W D L GD P 1. Real Sociedad (Q) 6 3 3 0 +5 12 2. Inter Milan (Q) 6 3 3 0 +3 12 3.
</item 187>

<item 188>
Chicago Fire vs Inter Miami live score, result, updates, highlights from Lionel Messi in MLS match (Sporting News, 2023-10-04T23:33:00+00:00)
For Chicago, Kei Kamara is on the bench, with Georgios Koutsias slotted in up front just as he was on the weekend. Mexican playmaker Jairo Torres sits, with
Fabian Herbers deployed on the right wing.

Lionel Messi misses his fourth straight Inter Miami game due to injury 🤕 pic.twitter.com/W1DRc9NJNo — B/R Football (@brfootball) October 4, 2023

45 mins to kickoff: Lineups are now exceedingly late, but while we wait, a nod to Chicago Fire striker Kei Kamara, who could tie Landon Donovan on the all-time
Major League Soccer scoring list tonight with a goal. Kamara's 144 goals are just one behind the former USMNT great, while Chris Wondolowski's 171 goals leads
the league's career chart.

Will @keikamara tie Landon Donovan tonight for second on the all-time scoring list?
</item 188>

<item 189>
MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (Sporting News, 2023-12-03T23:24:00+00:00)
Verdugo had been the Red Sox's starting outfielder for the last four seasons, coming over as the centerpiece in the trade that sent Mookie Betts to the Dodgers.
Verdugo hit .281 with 43 home runs, 206 RBI and 16 stolen bases over 2,071 plate appearances with Boston. He also led the American League in outfield assists in
2020 and 2023.

In return, Boston will get Weissert and two pitching prospects headlined by Fitts — the Yankees' No. 4-ranked pitching prospect and 12-ranked prospect overall.

Relievers Yates, Devenski get one-year deals for 2024

Date: Tuesday, Dec. 5

Source: Ken Rosenthal, The Athletic and Jeff Passan, ESPN

Veteran relievers Kirby Yates and Chris Devenski know where they'll be pitching in 2024, according to reports Tuesday.
</item 189>

<item 190>
Another cruel comeback sees Newcastle perish in group of death (The Independent - Sports, 2023-12-13T22:16:07+00:00)
Newcastle failed to clear as the ball ricocheted around their box before Olivier Giroud found Pulisic to poke in a shot. The American had been a target for
Newcastle last January; how they must now regret the fact he joined Milan in the summer.

Then, with 11 minutes remaining, Rafael Leao sprinted clear and shot against the post. If this had threatened to be the derby of the depleted, Milan had Leao
back for the first time in a month. Newcastle had Callum Wilson able to start, but their goal came from a less regular source, with a thunderbolt from
Joelinton.

Joelinton thumped home Newcastle’s goal (Reuters)

One of the great success stories of Howe’s reign, the misfit forward who was reinvented as a talismanic midfielder gave Newcastle a deserved lead. Joelinton’s
rasping, rising shot from the edge of the box flew past Mike Maignan. He had taken Miguel Almiron’s pass and teed himself up.
</item 190>

<item 191>
MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (Sporting News, 2023-12-03T23:24:00+00:00)
But MLB Network's Jon Morosi said it's unlikely the Jays will land both star players, reporting they might land one of the two, but they will not add both this
offseason.

Ohtani has already received several $500+ million offers

Date: Sunday, Dec. 3

Source: Jon Heyman, NY Post

It's no surprise the bidding for Ohtani is heating up, with the star expected to sign soon. And New York Post's Jon Heyman reported Ohtani has already received
several deals that have topped $500 million, which could mean he winds up being the first $600 million player in MLB history. He added there are believed to be
five teams in the running for Ohtani.

Decision near for Ohtani

Date: Sunday, Dec. 3

Source: Jon Morosi, MLB Network

Nothing gets the hot-stove crowd excited like a big move during the winter meetings, and the biggest move of the offseason could come this week in Nashville or
soon after.
</item 191>

<item 192>
Michigan sign-stealing scandal news: Latest updates on possible Jim Harbaugh suspension from NCAA cheating investigation (Sporting News,
2023-11-06T23:58:04+00:00)
“We went through and made sure we asked all the questions and got our compliance people involved. None of that came back at all. I can answer very strongly that
that did not happen.”

Michigan submits response to Big Ten

In the latest step toward a resolution, Michigan has submitted its response to the Big Ten's notice of discipline. ESPN reported earlier Wednesday that no
ruling from the conference is expected until Thursday, as the Big Ten is planning to "take time to absorb" what Michigan has to say.

Michigan has sent its response to the Big Ten, a school official tells ESPN. Commissioner Tony Petitti now must decide how to proceed with potential discipline.
— Adam Rittenberg (@ESPNRittenberg) November 8, 2023

Yahoo Sports obtained a copy of the 10-page letter sent by Michigan to the Big Ten.
</item 192>

<item 193>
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
</item 193>

<item 194>
MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (Sporting News, 2023-12-03T23:24:00+00:00)
4

Source: Jon Morosi, MLB Network

It's not surprising that any and all teams should be interested in Ohtani's services, but imagine the Braves landing the superstar? According to MLB Network's
Jon Morosi, the Braves are "engaged" in talks with Ohtani's camp. Imagine a lineup consisting of Ohtani, Ronald Acuna Jr., Ozzie Albies, Austin Riley and Matt
Olson?

Sources: Braves are among the teams still engaged with Shohei Ohtani’s camp, as I reported in this @MLBNetwork segment. @MLB pic.twitter.com/lP4lISzttN — Jon
Morosi (@jonmorosi) December 4, 2023

Korean star Jung Hoo Lee to be posted Monday

Date: Monday, Dec. 4

Source: Jeeho Yoo, Yonhap News

Star Korean outfielder Jung Hoo Lee is set for a move to MLB.
</item 194>

<item 195>
Shohei Ohtani rumors tracker: Latest news, updates on free agent's MLB future (Sporting News, 2023-11-27T21:20:11+00:00)
Interesting, certainly.

Mariners out of the Ohtani chase?

Date: Nov. 17

Source: Daniel Kramer, MLB.com

Here’s the key piece of the article: “Industry sources told MLB.com this week that landing Ohtani doesn’t appear to be within the Mariners’ realistic agenda
this offseason.”

In a way, that’s surprising. The Mariners seem to check a lot of boxes for Ohtani. They’re set up to win for a long time with a bunch of young starting pitchers
and a co-superstar in Julio Rodriguez. Plus, Ohtani would get to be part of the quest for the franchise’s first World Series title, he’d get to wear the same
uniform as his baseball hero, Ichiro, and he’s lived there in the offseason. So it must be about the money, and Seattle’s reluctance to even get in the
conversation. That’s gotta be super disappointing for Mariners fans starved for a title, right?
</item 195>

<item 196>
Shohei Ohtani rumors tracker: Latest news, updates on free agent's MLB future (Sporting News, 2023-11-27T21:20:11+00:00)
We have been promised very little of that, though. ESPN’s Jeff Passan reported this: “If visits between Ohtani and a team are reported publicly, it will be held
against the team.”

So, yeah. Probably won’t hear a ton, but that won’t stop the speculation. And it won’t stop us from passing along what precious few nuggets that are scattered
about.

MORE: Way-too-early MLB Power Rankings for 2024

Shohei Ohtani free agent rumors and updates

Ohtani has an 'affinity' for Boston, it seems

Date: Nov. 27

Source: Jeff Passan, ESPN

Hope everyone enjoyed the Thanksgiving holiday. Us baseball writers are pleased that Ohtani didn't decide to sign while the turkey was still warm. This isn't
exactly "breaking news" because rumors have been swirling, but it's an aside from an in-the-know reporter that just might give one fan base a little too much
hope and excitement.
</item 196>

<item 197>
Inter Miami season tickets: Lionel Messi demand causes 2024 prices soar to most expensive in world (Sporting News, 2023-10-04T22:12:56+00:00)
Inter Miami season tickets: Prices for 2024

The pricing structure for 2024 represents an enormous increase over the 2023 costs. The cheapest season ticket in 2023 was $485, but that will jump all the way
to $884, which is an increase of 78.8%. There is a discount for fans who renew by October 7.

Meanwhile, a season ticket in the lower-level midfield club area, which includes upscale food and beverage options, cost $3,600 in 2023 but will now run $7,650
for the 2024 season, an increase of 113%, more than doubling year-over-year.

Inter Miami 2024 season ticket prices

Prices below courtesy of Inter Miami season ticketing release via the Miami Herald on September 28, 2023. Sections 2 through B are considered "premium" seating,
while C through L are considered "standard."
</item 197>

<item 198>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
Messi joined Inter Miami with the club bottom of the Eastern Conference, and the gap was just too big to overcome. Messi's injury certainly played a role, but
even so, there was just not enough room for error.

It's official: Inter Miami has been mathematically eliminated from MLS playoff contention. pic.twitter.com/u39ZgeXI9M — Tom Bogert (@tombogert) October 8, 2023

Inter Miami vs FC Cincinnati: Second Half

90+3 min: With five minutes of added time on the board, Lionel Messi draws another foul in a very dangerous position, this one much more obvious for the
official to make. It's just outside the penalty area from a central position, and Messi stands over it yet again.

His effort on goal is close to finding the top-left corner, but it's just high, clipping off the very top of the crossbar.
</item 198>

<item 199>
Chicago Fire vs Inter Miami live score, result, updates, highlights from Lionel Messi in MLS match (Sporting News, 2023-10-04T23:33:00+00:00)
Frank Klopas withdraws Fabian Herbers and brings on an extra defender in Carlos Teran.

78th min: A crowd of 62,124 was announced for tonight's match, blowing out the old Chicago Fire record and setting a new club record at Soldier Field. They
didn't get to see Lionel Messi play, but they got to see their home team put on a rousing performance!

73rd min: GOAL! CHICAGO FIRE! Xherdan Shaqiri has his second as he skewers Inter Miami to put the match away! It's given away in midfield by Facundo Farias, and
Gaston Gimenez feeds Shaqiri through to begin the transitional play. Shaqiri, splitting two defenders, does it himself, cutting inside onto his left foot and
then burying the shot inside the near post past a helpless Drake Callender.

This one's over, and Inter Miami's playoff chances are on life support!

Shaqiri brace ✔️
</item 199>

<item 200>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
So close again for the hosts!

22' | Josef takes a chance and it hits the post🤯#MIAvCIN | 0-0 pic.twitter.com/BbD0dWKnzP — Inter Miami CF (@InterMiamiCF) October 8, 2023

20th min: Josef Martinez's hold-up play creates a chance for a charging Benja Cremaschi, but he puts his driven effort wide.

14th min: Inter Miami have a very dangerous free-kick as Josef Martinez is bundled over from behind by Junior Moreno. The ball is shaded right of the middle
just inches outside the penalty area, and it'll be Facundo Farias to take with his fellow Argentine Lionel Messi on the bench. The floated delivery find the
head of a teammate, but the shot is weak and easily caught by Roman Celentano.

12th min: Chance, FC Cincinnati! WHAT A SAVE DRAKE CALLENDER!
</item 200>
=== END ITEM id=11fc21ee1744fb4a ===
