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

=== ITEM id=98278bc5e4ff5cb5 ===
Gold sentences and facts:
Sentence 0: Johnny Cardoso had to pull out of the September camp due to an ankle injury, but he has returned to action with Brazilian club Internacional, indicating a return to fitness, and has been included on the squad.
  Fact 0.0: Johnny Cardoso had to pull out of the September camp due to an ankle injury.
  Fact 0.1: Johnny Cardoso has returned to action with Brazilian club Internacional.
  Fact 0.2: Johnny Cardoso's return to action indicates a return to fitness.
  Fact 0.3: Johnny Cardoso has been included on the squad.
Sentence 1: The only injury absence for Canada at the moment is striker Lucas Cavallini, who withdrew from the squad prior to the two matches, replaced by Jacen Russell-Rowe.
  Fact 1.0: Lucas Cavallini is the only injury absence for Canada at the moment.
  Fact 1.1: Lucas Cavallini is a striker.
  Fact 1.2: Lucas Cavallini withdrew from the squad prior to the two matches.
  Fact 1.3: Jacen Russell-Rowe replaced Lucas Cavallini.

Retrieved items:
<item 1>
USA squad for October friendlies 2023: USMNT roster for friendly matches vs Germany, Ghana (Sporting News, 2023-10-04T22:42:00+00:00)
With Berhalter having since confirmed the two have broken the ice and talked over the phone, they will now look to move forward without any more personal
conflict.

After the October roster release, Berhalter confirmed that the two spoke "weeks ago" on Zoom, with the U.S. head coach appreciative of Reyna's willingness to
move forward. He spoke that because Reyna has not yet played for his club this season, their goal will be to "get him minutes" so he can build his fitness and
return to Dortmund in the best position possible to begin his club campaign.

Berhalter stated that they see Reyna being able to play three different positions: central midfielder, attacking midfielder, and winger, with further
clarification being his skill-set fitting a "between the lines" style of wide play if he were deployed on the wing, as opposed to one glued to the touchline.
</item 1>

<item 2>
Canada vs Jamaica live score, updates, highlights, result from CONCACAF Nations League quarterfinal second leg (Sporting News, 2023-11-21T22:35:30+00:00)
Jamaica's best chance so far.

29 mins: Canada 1-0 Jamaica, 3-1 aggregate

Nicholson finds himself through on goal for Jamaica after the lofted pass but he can only spoon a shot well wide. In any case, the offside flag is raised once
the play is over.

25 mins: GOAL - Canada 1-0 Jamaica (Alphonso Davies), 3-1 aggregate

And there it is. Canada take the lead through Alphonso Davies. The Bayern star initially sprays the ball out wide to David, who plays an inch-perfect pass to
Davies in the six-yard box. Blake blocked Davies' goal-bound effort but it looped up, hit the crossbar and then spun in, with Larin making sure he didn't touch
the ball in case he was offside.

21 mins: Canada 0-0 Jamaica, 2-1 aggregate

Still goalless here at BMO Field.
</item 2>

<item 3>
USA vs Germany player ratings: USMNT defensive errors blight positive performance by Pulisic, Weah (Sporting News, 2023-10-14T22:46:31+00:00)
Matt Turner says no ❌



Watch USA vs. Germany live on TNT or Max 📺 pic.twitter.com/x2HslCk3s2 — B/R Football (@brfootball) October 14, 2023

RB: Joe Scally — 6

Joe Scally was tidy in possession, and while he offered very little in the attack, that was largely by design as they didn't need him on that right side with
Tim Weah cooking.

Scally defended ok, and wasn't guilty of any big mistakes, which is more than most of the other U.S. defenders can say. It wasn't a standout performance by any
means, and the whole back line has some soul searching to do, but others were far more culpable than the Borussia Monchengladbach man.
</item 3>

<item 4>
Canada vs Jamaica live score, updates, highlights, result from CONCACAF Nations League quarterfinal second leg (Sporting News, 2023-11-21T22:35:30+00:00)
Jamaica match live, providing score updates, commentary and highlights as they happened.

Canada vs. Jamaica result (full-time)

Score Aggregate Goal scorers Canada 2 4 Alphonso Davies (25)

Ismael Kone (69) Jamaica 3 4 Shamar Nicholson (63), (66)

Bobby De Cordova-Reid (78)

Kickoff: 7:30 p.m. local (7:30 p.m ET / 4:30 p.m.
</item 4>

<item 5>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
Jamaica lineup (4-4-2, right to left): Blake (GK) – Leigh, Pinnock, Bernard, Lembikisa – Decordova-Reid, Latibeaudiere, Johnson, Bailey – Antonio, Nicholson

Attacking midfielder Liam Millar was out with a calf injury for Canada, whose interim head coach Biello says his players are on a "mission" to progress.

"We know that these matches ​will be​ against a solid opponent in difficult conditions," Biello added. "That is why ​ we decided on an experienced and seasoned
group of players who are used to high-pressure games.”
</item 5>

<item 6>
USA vs Germany player ratings: USMNT defensive errors blight positive performance by Pulisic, Weah (Sporting News, 2023-10-14T22:46:31+00:00)
While Christian Pulisic starred on the left, Tim Weah was equally devastating down the right, dazzling with electric pace and good link-up.

Weah's biggest moment came when he scorched Robin Gosens on the wing in the first half, knocking it past the German defender and then beating him with
blistering speed to get back on the ball. Weah's statistical haul don't quite do him justice, but he was a threat throughout his 66 minutes of action.

ST: Folarin Balogun — 7

U.S. fans are salivating for Folarin Balogun to get more touches up front, and as Gregg Berhalter foreshadowed pre-match, they made a clear attempt to do that.
Gio Reyna and Tim Weah did the most of the work in that regard,

LW: Christian Pulisic — 9

There's no doubting who remains the most electric and incisive U.S.
</item 6>

<item 7>
What USMNT can expect from Julian Nagelsmann, Germany in first match for new manager (Sporting News, 2023-10-06T20:56:33+00:00)
There are no natural right-backs on the roster, meaning he will either have to pidgeonhole a center-back (Antonio Rudiger or Niklas Sule) out wide, sacrifice
Josh Kimmich's presence in midfield to move him back, or move Pascal Gross back. None of those are ideal options.

Whether Nagelsmann deploys a 4-2-3-1 or a 3-2-4-1, the tactical approach will likely remain the same.

Getting the best out of young superstar Jamal Musiala will be one of the most important aspects of Nagelsmann's tenure, as Musiala has blossomed into a
world-class talent at Bayern Munich, but the 20-year-old has just one goal in 23 international caps to this point.

Nagelsmann will also look to introduce a few overlooked players, starting with Robert Andrich who could factor into the midfield setup as a traditional No. 6,
especially as Ilkay Gundogan enters the twilight of his career.
</item 7>

<item 8>
Canada vs Jamaica live score, updates, highlights, result from CONCACAF Nations League quarterfinal second leg (Sporting News, 2023-11-21T22:35:30+00:00)
Especially when Canada were cruising with a 3-1 aggregate lead until the 62nd minute.

78 mins: GOAL - Canada 2-3 Jamaica (Bobby De Cordova-Reid), 4-4 aggregate

Jamaica are going through as it stands on away goals. The Fulham attacker converts from the spot after a handball from Eustaquio and they are back in front on
the night.

74 mins: Canada 2-2 Jamaica, 4-3 aggregate

Triple change for Canada. Junior Hoilett, Jonathan Osorio and Mark Kaye come on for Cyle Larin, Ismael Larin and Tajon Buchanan.

69 mins: GOAL - Canada 2-2 (Ismael Kone), 4-3 aggregate

Canada strike back. What an absolute rollercoaster. Davies floats in a deft cross and Kone's redirects it over Blake to send the crowd wild.
</item 8>

<item 9>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
It's a Concacaf QUARTER-FINAL with Copa América on the LINE! 🔥 pic.twitter.com/sF7P7IkL0v — Canada Soccer (@CanadaSoccerEN) November 17, 2023

1 hour 45 mins to kick: Last time these two teams played, it was a momentous occasion for Canada. Les Rouges ran away as 4-0 winners, qualifying for the 2022
World Cup in the process, their first trip to the big FIFA dance in over 30 years.

#CANMNT's last time out vs. Jamaica 🇯🇲



A convincing 4-0 win as we qualified for the @FIFAWorldCup 💪
</item 9>

<item 10>
USA vs Germany player ratings: USMNT defensive errors blight positive performance by Pulisic, Weah (Sporting News, 2023-10-14T22:46:31+00:00)
CM: Gio Reyna — 7

In his first 45 minutes of international football under Gregg Berhalter since the World Cup fallout, Gio Reyna was his usual self, drawing the attention of
German defenders and proving visionary with his passing. He combined with Folarin Balogun on a number of occasions on the counter, which is a link-up that U.S.
fans have been begging for more of.

Reyna was only fit for 45 minutes of play here as he returns from a leg injury, but it's no coincidence that Germany truly secured midfield dominance when he
came off the field. A promising performance for the young playmaker who should head back to Borussia Dortmund after this international break with plenty of
confidence moving forward.

RW: Tim Weah — 8

Though Germany carved the U.S. defense to pieces, their attacking threat remained strong, and almost all the danger came from the wings.
</item 10>

<item 11>
Gio Reyna looks good in start for USMNT vs. Germany, but those involved in the finish are punished in 3-1 defeat (Sporting News, 2023-10-14T23:41:07+00:00)
So many national team fans sided with Reyna during the controversy that developed as the team competed at last winter's World Cup. They got what they argued for
in this game, but not what they wished.
</item 11>

<item 12>
Canada vs Jamaica live score, updates, highlights, result from CONCACAF Nations League quarterfinal second leg (Sporting News, 2023-11-21T22:35:30+00:00)
Canada vs Jamaica live stream, TV channel

TV channel Streaming Canada OneSoccer Fubo USA — Paramount+

English language broadcasts of the entire CONCACAF Nations League, with the exception of USMNT matches, can be found in the United States exclusively on CBS
streaming service Paramount+.

In Canada, the match can be found on OneSoccer, which is available to stream on Fubo.
</item 12>

<item 13>
USA vs Germany player ratings: USMNT defensive errors blight positive performance by Pulisic, Weah (Sporting News, 2023-10-14T22:46:31+00:00)
The Celtic defender had 22 touches and gave away possession just two times, completing two dribbles and making two clearances. Carter-Vickers was not a target
for Germany to attack nearly as much as the other three defenders on the pitch, a strong nod to his abilities.

65th min: Brenden Aaronson — 7

Probably the the U.S. substitute to make the biggest impact, Brenden Aaronson was bright in the attack, dazzling with his dribbling skills and helping usher the
U.S. forward amidst a second-half onslaught from Germany. A good showing from the Union Berlin winger who needs confidence at the moment.

65th min: Ricardo Pepi — 5

It wasn't an ideal situation for Ricardo Pepi to enter in, coming on with the U.S. shell-shocked from the quickfire Germany double. Still, he provided very
little up front, with just eight touches in 24 minutes of action.
</item 13>

<item 14>
Argentina vs Paraguay live score, result, updates, highlights from CONMEBOL World Cup qualifying (Sporting News, 2023-10-12T23:22:00+00:00)
Messi missed the last match against Bolivia, and missed four Inter Miami games after, but he returned for a half-hour of action in their final fixture before
the international break. However, he doesn't start, but is reportedly fit enough to come off the bench for most or all of the second half.

Nicolas Tagliafico started both matches in September, and while Marcos Acuna is back with the team following an injury, the former retains his starting spot.
Messi's club teammate Facundo Farias was also included on the roster but it'd be surprising if he saw the field.

Argentina starting lineup (4-3-3): E. Martinez (GK) — Molina, Romero, Otamendi, Tagliafico — De Paul, Mac Allister, E. Fernandez — J. Alvarez, L. Martinez, N.
Gonzalez.
</item 14>

<item 15>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
To sum it up: oof pic.twitter.com/FRlizvoajM — Alexandre Gangué-Ruzic (@AlexGangueRuzic) November 17, 2023

1 hour 15 mins to kick: The weather in Kingston is torrential, and it's been raining hard for quite some time now. It's at the point where you wonder if this
match will even take place, and there seems to be some initial chatter of it possibly being called off. Postponing international matches is extremely difficult,
but player safety has to be considered.

They will have to make a call soon, as starting lineups are due in 15 minutes.

Okay, remember when we said to bring 10ft x 10ft tarps?
</item 15>

<item 16>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
Bailey drags his first-time shot wide of the far post. Heimir Hallgrimsson applauds as Bailey's runs continue to cause Canada problems.

13 mins: Jamaica 0-0 Canada

Leon Bailey can only nod the freekick on. Milan Borjan scoops the ball up in Canada's goal.

12 mins: Jamaica 0-0 Canada

Jamaica win a freekick beyond the halfway line on the right and load the box. Well, it's not quite the penalty area, but there's a long line of players awaiting
the delivery just outside of it.

9 mins: Jamaica 0-0 Canada

Best chance so far for Canada! Jonathan David breaks free inside the Jamaica penalty area on the right, sending Greg Leigh off balance and coming under pressure
from Daniel Johnson as he closes in on goal.

The striker can only poke a low shot gently towards goalkeeper Andre Blake, who gathers.
</item 16>

<item 17>
USA vs Germany player ratings: USMNT defensive errors blight positive performance by Pulisic, Weah (Sporting News, 2023-10-14T22:46:31+00:00)
RENTSCHLER FIELD, HARTFORD — The United States appeared well positioned to fight with a European power through 45 minutes, but the house of cards came crashing
down after the break as the U.S. men's national team succumbed to a 3-1 defeat to Germany in Hartford.

Presented with a chance to test themselves against a world-class opponent on home soil, the U.S. entered the break level as a Christian Pulisic stunner was
cancelled out by Ilkay Gundogan's poaching.

Yet after halftime, as Gio Reyna was withdrawn from his first start back under Gregg Berhalter to build his fitness, the U.S. midfield was overrun and the
defense committed a multitude of errors to allow the Germans to gain full control of proceedings.

"It’s frustrating because its just little moments," said U.S. goalkeeper Matt Turner after the match. "Little moments made a big difference at the World Cup,
and it’s kinda the same story here.”
</item 17>

<item 18>
Canada vs Jamaica live score, updates, highlights, result from CONCACAF Nations League quarterfinal second leg (Sporting News, 2023-11-21T22:35:30+00:00)
That would allow them to rotate Kamal Miller out, who picked up a yellow card in the first leg, keeping him safe for the semifinals.

In would step Alistair Johnston and Derek Cornelius, with Steven Vitoria retained alongside them.

The only injury absence for Canada at the moment is striker Lucas Cavallini, who withdrew from the squad prior to the two matches, replaced by Jacen
Russell-Rowe.

Canada projected starting lineup (3-5-2): Borjan (GK) — Cornelius, Vitoria, Johnston — Laryea, Eustaquio, Kone, Kaye, Davies — David, Larin.

Jamaica saw star striker Michail Antonio go down with a gutting ACL injury in the first leg, and he now begins a lengthy rehab process. West Ham are reportedly
furious about how it was handled, angered by both the conditions of the pitch in Jamaica and the fact he played another 10 minutes after sustaining the injury.
</item 18>

<item 19>
Canada vs Jamaica live score, updates, highlights, result from CONCACAF Nations League quarterfinal second leg (Sporting News, 2023-11-21T22:35:30+00:00)
The Bayern star saw his shot saved onto the crossbar before the ball spun in on the goal line.

This gave Canada a 3-1 aggregate lead and if it wasn't for Jamaican stopper Andre Blake, there could have easily been a couple more goals, making two great
saves from Cyle Larin prior to Davies' opener.

However, the home side couldn't get the second goal and Jamaica grew in confidence, particularly after half-time.

In three second-half minutes, the tie was blown apart by two goals from Shamar Nicholson. A Canadian mistake handed the first to him on a plate before Demarai
Gray's individual brilliance set up the second for a tap-in.

With the scoreline 2-1 on the night, the match was destined for extra time and penalties with a 3-3 aggregate.

But Jamaica could barely contemplate possible glory before Ismael Kone's header made it 2-2 on the night and gave Canada a single-goal aggregate advantage.
</item 19>

<item 20>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
ET. We continue to stand by for more official updates from Canada Soccer.

If played, the rain-soaked conditions could rival those of the match Canada played in Honduras in the summer of 2022, which was wet and wild.

50 mins 1 hour 50 mins to potential kick: ** Tonight's match will not kick off on time**

Our first true update from Canada Soccer concerning tonight's match states that kickoff has been pushed back at least an hour. The statement claims that the
match will not kickoff before 8 p.m. ET, language which seems to leave the possibility open for further postponements or even calling off the game. We will keep
you updated as we get more information.

UPDATE: Tonight's #CanMNT vs. Jamaica @CNationsLeague Match will not kickoff before 8PM ET due to "on-field issues"
</item 20>

<item 21>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
The striker can only poke a low shot gently towards goalkeeper Andre Blake, who gathers.

7 mins: Jamaica 0-0 Canada

There isn't a great deal of action to report in the sunshine. Here's how Canada looked before kickoff.

4 mins: Jamaica 0-0 Canada

Jamaica should have scored! Leon Bailey is through on goal from a long ball but produces a tame, rushed finish that drops comfortably wide of Milan Borjan's
goal with the goalkeeper well off his line.

Manager Heimir Hallgrimsson turns and shows his frustration on the sideline, while Bailey - justifiably - looks sheepish. That was well short of the quality
he's capable of.

2 mins: Jamaica 0-0 Canada

Leon Bailey canters along the left flank and sends in a dangerous low cross which Canada do well to clear. Bailey is adjudged to have been offside.
</item 21>

<item 22>
USA vs Germany player ratings: USMNT defensive errors blight positive performance by Pulisic, Weah (Sporting News, 2023-10-14T22:46:31+00:00)
CB: Chris Richards — 4

Statistically, Chris Richards had a pretty good match, missing with just one pass of his 42 attempted and not being beaten at any point by any German attackers.
Yet his lack of volume speaks... well, volumes.

Richards was off the pace for much of his 65 minutes, and failed to get involved as his teammates were beaten repeatedly on the dribble. It was Richards'
positioning that let him down, and he should have been more involved with the U.S. under siege in such an open match.

CB: Tim Ream — 5

Chris Richards often left Tim Ream on an island, and the 36-year-old just could not cope with the waves of German attackers.

The third German goal was emblematic of this lack of chemistry between the two U.S.
</item 22>

<item 23>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
The visiting bench celebrate but their exuberance is cooled by an offside flag going up. There will be a VAR check...

54 mins: Jamaica 0-1 Canada

Here's how Jamaica started.

51 mins: Jamaica 0-1 Canada

Canada go close! Jonathan David nears the centre of the penalty area in a central position and lashes a dipping shot towards goal which Andre Blake does well to
tip behind.

48 mins: Jamaica 0-1 Canada

There's a scene that looks better suited to WWE as Richie Laryea and Shamar Nicholson both dive to the floor following a full-throttle tussle for the ball on
the flank.

Referee Mary Penso rushes in to calm the situation down. Jamaica's Nicholson needs to keep his cool, having been booked during the first half.

46 mins: Jamaica 0-1 Canada

Jamaica restart the action!
</item 23>

<item 24>
USA vs Germany player ratings: USMNT defensive errors blight positive performance by Pulisic, Weah (Sporting News, 2023-10-14T22:46:31+00:00)
Dest was lively up front as he combined with Christian Pulisic and worked very well on the ball. He got Mats Hummels booked on a counter-attack and delivered a
few very quality crosses.

Dest was also guilty of some of the game's worst defensive errors. He was completely non-existent as Leroy Sane blazed by him on the first Germany goal, and he
nearly got his team in trouble again right before halftime by holding onto the ball too long after making an interception rather than just clearing it out of
danger. Filling in for Antonee Robinson at left-back rather than his natural right, Germany targeted him on multiple occasions, to great profit.

He had a few good moments guarding Leroy Sane in the second half, but he was a top culprit for Germany's second goal by playing Niklas Fullkrug onside. If the
U.S.
</item 24>

<item 25>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
Canada lineup (4-4-2, right to left): Borjan (GK) — Laryea, Vitoria, Miller, Adekugbe – Buchanan, Kone, Eustaquio, Davies – Larin, David

How to watch Jamaica vs Canada

Here's how to watch this CONCACAF Nations League match across selected areas of the world's major regions:

Region TV Streaming USA — Paramount+ Canada Fubo Canada, OneSoccer CONCACAF Go app UK — CONCACAF Go, YouTube Australia — CONCACAF Go, YouTube India — CONCACAF
Go, YouTube Hong Kong — CONCACAF Go, YouTube Malaysia — CONCACAF Go, YouTube Singapore — CONCACAF Go, YouTube New Zealand — CONCACAF Go, YouTube

USA: This game is available for streaming via Paramount+.

Canada: Fans in Canada can watch on Fubo Canada, OneSoccer and via CONCACAF's Go app and YouTube channel.
</item 25>

<item 26>
USA squad for October friendlies 2023: USMNT roster for friendly matches vs Germany, Ghana (Sporting News, 2023-10-04T22:42:00+00:00)
MORE: Breaking down Germany squad, tactics as Julian Nagelsmann debuts as manager

USA roster for October friendlies vs Germany, Ghana

The USMNT squad for the October friendlies was announced on Thursday, October 5. Gregg Berhalter has called in 23 players, which is one fewer than were brought
in for the friendlies against Uzbekistan and Oman last month.

Below is the official 23-man roster for the upcoming October friendlies against Germany and Ghana.

PSV midfielder Malik Tillman was forced to withdraw from the squad due to injury, with Alex Zendejas of Club America named to the roster in his place.

MORE: Tracking every goal scored by Christian Pulisic at new club AC Milan

Pos Name Club Caps Goals GK Ethan Horvath Nott. Forest (ENG) 9 0 GK Matt Turner Nott. Forest (ENG) 33 0 DEF Cameron Carter-Vickers Celtic (SCO) 12 0 DEF Sergino
Dest PSV Eindhoven
</item 26>

<item 27>
What USMNT can expect from Julian Nagelsmann, Germany in first match for new manager (Sporting News, 2023-10-06T20:56:33+00:00)
Along the back, Nagelsmann has oddly selected five center-backs compared to just two natural full-backs in David Raum and Robin Gosens, both left-sided players,
possibly indicating a desire to play a three-CB system, although it's hard to know for sure as Nagelsmann preferred a 4-2-3-1 for much of his club managerial
career.

One of the center-backs present in the squad is Mats Hummels, who has not been called in since 2021 and dropped for the entirety of Hansi Flick's time in
charge. This came at the expense of Hummels' Borussia Dortmund teammate Nico Schlotterbeck.

First national team call-ups were handed to Kevin Behrens of Union Berlin, Chris Fuhrich of Stuttgart, and Robert Andrich of Bayer Leverkusen.
</item 27>

<item 28>
Canada vs Jamaica live score, updates, highlights, result from CONCACAF Nations League quarterfinal second leg (Sporting News, 2023-11-21T22:35:30+00:00)
Hoilett blasts a shot well over the bar from outside the box.

90 mins: Canada 2-3 Jamaica, 4-4 aggregate

There will be nine minutes of added-on time. As it stands Jamaica are through on away goals. What a result this could be.

88 mins: Canada 2-3 Jamaica, 4-4 aggregate

Canada are dominating with their man advantage. David gets a free header in the six-yard box but it balloons over the bar. That was a decent chance.

84 mins: RED CARD (Demarai Gray) Canada 2-3 Jamaica, 4-4 aggregate

What a brain-fade by Jamaica's Gray. He gets two yellow cards in a minute and is dismissed. He booted the ball away for no reason. Clear second yellow card. Can
they hold on now?

83 mins: Canada 2-3 Jamaica, 4-4 aggregate

What an incredible result this would be for Jamaica.
</item 28>

<item 29>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
Jamaica vs Canada result

Score Goal scorers Jamaica 1 Shamar Nicholson (58) Canada 2 Jonathan David (45 +2), Stephen Eustaquio (85)

Starting lineups:

Jamaica (4-4-2, right to left): Blake (GK) — Leigh, Pinnock, Bernard, Lembikisa — Decordova-Reid, Latibeaudiere, Johnson, Bailey — Antonio, Nicholson

Canada (4-4-2, right to left): Borjan (GK) — Laryea, Vitoria, Miller, Adekugbe — Buchanan, Kone, Eustaquio, Davies — Larin, David

In a game rearranged for Saturday after heavy rain flooded parts of Kingston's Independence Park on Friday, David capitalised on a skilful turn and cross from
Cyle Larin to score his 26th international goal as part of a dominant first half in which his side had four of the five attempts on target.
</item 29>

<item 30>
Watch Argentina vs Paraguay live stream, TV channel, lineups, betting odds for World Cup qualifying match (Sporting News, 2023-10-12T21:11:00+00:00)
Forward Miguel Almiron is Paraguay's most prominent goalscoring threat and is in good form, with three goals in his past five matches for Newcastle United.

Paraguay have questions at goalkeeper, as mainstay Antony Silva has been phased out, leaving three inexperienced internationals currently on the roster. New
York Red Bulls starter Carlos Coronel earned his first two caps in the September matches and he remains in net here. Lionel Messi's Inter Miami teammate Diego
Gomez was named to the Paraguay roster but was forced to withdraw due to injury.

Paraguay starting lineup (5-4-1): C. Coronel (GK) — I. Ramirez, G. Gomez, Balbuena, Alonso, Espinoza — R Sanchez, Campuzano, Almiron, Bareiro — Sosa.

Argentina vs Paraguay betting odds & lines

In Canada, bet CONMEBOL at Sports Interaction: See the latest odds for Argentina vs Paraguay here
</item 30>

<item 31>
USA vs Germany player ratings: USMNT defensive errors blight positive performance by Pulisic, Weah (Sporting News, 2023-10-14T22:46:31+00:00)
The third German goal was emblematic of this lack of chemistry between the two U.S. center-backs: Richards stepped up to guard a free Niklas Fullkrug who got by
Sergino Dest, and Ream was unaware as that left Leroy Sane free on goal himself. These two just didn't have it, and Ream was powerless to pick up the slack.

Jamal Musiala dances through the USA defense and Germany lead 3-1 😮‍💨



Watch USA vs. Germany live on TNT or Max 📺 pic.twitter.com/PdjsjkObZR — B/R Football (@brfootball) October 14, 2023

LB: Sergino Dest — 4

If it were possible to give Sergino Dest two different scores, one for the attacking half and one for the defensive half, we'd do it, but that's not how this
works.
</item 31>

<item 32>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
Which looks like this 😅👇 pic.twitter.com/iPhqIdvgCo — OneSoccer (@onesoccer) November 17, 2023

1 hour to kickoff: Lineups have yet to be released, and the likelihood of this match being played seems to be thinning by the moment. The Canada Soccer social
media admin just went on Instagram Live to show the conditions at Independence Park, and they are apocalyptic. The individual said on the live social media
broadcast that "it's not looking likely" the game will be played.

The @CanadaSoccerEN admin just went live on Instagram to showcase the state of the pitch ahead of tonight’s #CanMNT match😂
</item 32>

<item 33>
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
</item 33>

<item 34>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
Bailey is adjudged to have been offside.

1 min: Jamaica 0-0 Canada

Glorious-looking conditions in Kingston this morning, thankfully, with sunshine and a picturesque, tree-filled backdrop to this stadium.

It's a quiet start between these sides, Jamaica in their familiar yellow and green home strip, Canada in dark blue.

20 mins to kickoff: Here's how Canada prepared.

Time to get loose 🏃 pic.twitter.com/fWUbJQQiyp — Canada Soccer (@CanadaSoccerEN) November 18, 2023

40 mins to kickoff: Jamaica's lineup (4-4-2, right to left): Blake (GK) – Leigh, Pinnock, Bernard, Lembikisa – Decordova-Reid, Latibeaudiere, Johnson, Bailey –
Antonio, Nicholson

1 hour to kickoff: Team news!
</item 34>

<item 35>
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
</item 35>

<item 36>
Gio Reyna looks good in start for USMNT vs. Germany, but those involved in the finish are punished in 3-1 defeat (Sporting News, 2023-10-14T23:41:07+00:00)
Sergino Dest allowed the ball to deflect off his foot and into dangerous territory at the top of the box, de la Torre became a spectator with a too-great view
and central defender Chris Richards missed two opportunities to shut down the threat. McKennie, central defender Tim Ream and right back Joe Scally all bore
some responsibility for the second.

“When you watch the goals back — I had the opportunity to do that in the coaches’ office — it’s really these fine moments, these split seconds where you need to
be well-positioned, not open up any gaps in your back line,” Berhalter said. “And that’s where it went wrong.”

With the attempt to transform Musah into some semblance of Adams, though, it almost was certain to go wrong. The USMNT conjured a more compelling attack because
of Reyna’s presence, but the ability to control the game went missing.
</item 36>

<item 37>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
The Canada goalkeeper was clutching his left calf.

Shamar Nicholson, who appeared to be the possible culprit, exchanges a hug with Borjan after he rises to his feet but is still booked for his trouble.

39 mins: Jamaica 0-0 Canada

Leon Bailey hits the crossbar! Bobby De Cordova-Reid sends a corner towards the far post, where Bailey beats his man with his run and sends his low first-time
strike against the near post and away.

Jamaica could not have come any closer!

36 mins: Jamaica 0-0 Canada

Canada have had the better of the action since the drinks break. Alphonso Davies fails to beat the first defender with a corner from the right, but Canada find
him in a good position on the same flank again, from where he whips a cross towards Jonathan David at the far post.

The forward loops a header back in the opposite direction, and the backtracking Andre Blake stretches to claim with reasonable ease.
</item 37>

<item 38>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
Officially the fourth time they've hit the woodwork, although this one wasn't quite as dramatic.

89th min: Lionel Messi draws a very contentious foul by Yuya Kubo whose tackle from behind looked clean but draws a whistle regardless. Messi's delivery from a
deep central position is floated in and headed out by Matt Miazga for a corner.

The ensuing set-piece is played short and eventually comes to Messi whose deep delivery is seeking the far corner but nervously tapped wide by Roman Celentano.
Eventually, a foul by Messi ends the chance and leaves Santiago Arias rolling around on the ground.

88th min: Two more changes for FC Cincinnati as Dominique Badji enters for Luciano Acosta, whose night is done a few minutes early despite trailing by a goal in
the Golden Boot race. Malik Pinto also comes on for Brandon Vazquez.
</item 38>

<item 39>
USA vs Germany player ratings: USMNT defensive errors blight positive performance by Pulisic, Weah (Sporting News, 2023-10-14T22:46:31+00:00)
player is, as Christian Pulisic once again backed up his nickname of 'Captain America'. The first half stunner was emblematic of his performance, but beyond
that he constantly proved a threat to German's out-of-position right-back Jonathan Tah.

Pulisic completed 27 of 29 passes, a tidy haul for a player of his attacking intent, and created two chances in addition to getting the goal. His corners remain
awful, and it's a wonder why he is still on duty for that role, but otherwise Pulisic was a menace.

Christian Pulisic with an absolute banger 🚀



Watch USA vs.
</item 39>

<item 40>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
33 mins: Jamaica 0-0 Canada

Alphonso Davies has a chance to send in a freekick from a useful position not far from the Jamaica penalty area in the right channel.

His low delivery bobbles through almost everyone before the hosts clear.

30 mins: Jamaica 0-0 Canada

The action resumes with a goalkick to Canada. The game has been played at a ponderous pace at times – you sense these teams need to up the ante if a
breakthrough is to come before the interval, although perhaps both are happy to remain cagey during the early stages of the tie.

27 mins: Jamaica 0-0 Canada

Drinks break time. Jamaica coach Heimir Hallgrimsson is wearing a fetching back-to-front white baseball cap as he offers instructions to Trivante Stewart, among
others.

A man in a marvellous yellow wig and black-and-yellow tracksuit can be seen in the stands, which are somewhat sparsely populated.
</item 40>

<item 41>
USA squad for October friendlies 2023: USMNT roster for friendly matches vs Germany, Ghana (Sporting News, 2023-10-04T22:42:00+00:00)
Cameron Carter-Vickers Celtic (SCO) 12 0 DEF Sergino Dest PSV Eindhoven (NED) 28 2 DEF DeJuan Jones New England Revolution (USA) 7 0 DEF Kristoffer Lund Palermo
(ITA) 2 0 DEF Kevin Paredes Wolfsburg (GER) 1 0 DEF Tim Ream Fulham (ENG) 52 1 DEF Chris Richards Crystal Palace (ENG) 12 1 DEF Miles Robinson Atlanta United
(USA) 27 3 DEF Joe Scally Gladbach (GER) 6 0 MID Johnny Cardoso Internacional (BRA) 7 0 MID Luca de la Torre Celta Vigo (SPA) 17 0 MID Lennard Maloney
Heidenheim (GER) 0 0 MID Weston McKennie Juventus (ITA) 46 11 MID Yunus Musah AC Milan (ITA) 29 0 MID Gio Reyna Borussia Dortmund (GER) 20 4 MID Malik Tillman
</item 41>

<item 42>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
All patrons who bought tickets will be allowed to enter the Grandstand only. Those with scanned tickets will be given appropriate credit to enter.⚽️🇯🇲
pic.twitter.com/Duc0R5tnn4 — Official J.F.F (@jff_football) November 18, 2023

Two hours to kickoff: Hello and welcome to our coverage of this rescheduled game between Jamaica and Canada! Stick with us - heavy rain permitting - for live
updates as the match finally takes place.

UPDATE: Concacaf has rescheduled #CANMNT’s @CNationsLeague match due to adverse weather conditions and it will be played at 10:30AM ET tomorrow morning.
pic.twitter.com/JsTuer642p — Canada Soccer (@CanadaSoccerEN) November 18, 2023

UPDATE (8:35 p.m. ET): Canada Soccer has made the postponement official, as the match will kick at 10:30 a.m.
</item 42>

<item 43>
Canada vs Jamaica live score, updates, highlights, result from CONCACAF Nations League quarterfinal second leg (Sporting News, 2023-11-21T22:35:30+00:00)
They seem to be deflated by missing the chance to equalise this leg. They need to find something.

52 mins: Canada 1-0 Jamaica, 3-1 aggregate

Been a great start to the half by Jamaica. Constant pressure. Bailey looks dangerous. Canada needs to ride this storm.

48 mins: Canada 1-0 Jamaica, 3-1 aggregate

Bailey strikes the crossbar. The Aston Villa winger's shot hits the underside of the bar, bounces on the line and is cleared. Jamaica appeal in vain that the
ball crossed the line. Ridiculously close to an equaliser.

Second half: Canada 1-0 Jamaica, 3-1 aggregate

We are underway in the second period. Can Jamaica strike early or will it be a Canadian cruise?
</item 43>

<item 44>
Gio Reyna looks good in start for USMNT vs. Germany, but those involved in the finish are punished in 3-1 defeat (Sporting News, 2023-10-14T23:41:07+00:00)
.@pulisic with a SCREAMER to open the scoring 😱 pic.twitter.com/KlG0oMeNPm — U.S. Men's National Soccer Team (@USMNT) October 14, 2023

“I think we created some problems,” Berhalter said. “And then just the threat we had a lot in the first half was really good. It put Germany on their heels at
times. But to me, it’s also about controlling the tempo of the game, and that’s what we really need to learn.”

It was a victory of sorts for Reyna to play 45 minutes after he’d gone only 27 in his one club appearance this season for Borussia Dortmund. He’d been injured
in June while playing for the U.S. and missed all of preseason training and nearly two months of the Bundesliga season.

“The goal is to send him back to Dortmund in a really good spot,” Berhalter said.
</item 44>

<item 45>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
Important midfielder Gregore, who has missed most of the season with a foot injury, is back in training and should return to the field at some point, although
when is not known. Defender Tomas Aviles is back from suspension and starts in the three center-back system.

Inter Miami starting lineup (5-3-2): Callender (GK) — Yedlin, Aviles, Kryvtsov, Miller, Allen — Ruiz, Busquets, Cremaschi — Farias, Martinez.

Inter Miami subs (12): Dos Santos (GK), Sailor, Taylor, Mota, Arroyo, Ulloa, Robinson, Messi, Stefanelli.

Defender Alvas Powell is suspended for the match after being sent off against the New York Red Bulls last time out, with Santiago Arias stepping in at
right-back.
</item 45>

<item 46>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
They tried to wait it out tonight, but it just wasn't to be.

When Canada Soccer make the decision official, we will pass that information along as well as any contingency plan made public as well for if the pitch remains
unplayable at the new time.

Jamaica vs. Canada has been rescheduled to 10.30 AM ET tomorrow.#CanMNT — Oliver Platt (@plattoli) November 18, 2023

50 mins to potential kickoff: No word on tonight's match inside an hour until the possible kick time is not good news, as further delay could mean the
federation's officials are hashing out alternate plans.

It sounds like a decision will be made soon on whether tonight's match can go ahead. If it is necessary to push the game back, they would likely try to play
tomorrow, but if the pitch is still unplayable at that point, then further action would need to be taken.
</item 46>

<item 47>
Canada vs Jamaica live score, updates, highlights, result from CONCACAF Nations League quarterfinal second leg (Sporting News, 2023-11-21T22:35:30+00:00)
Under the lights 🏟️ pic.twitter.com/PQjPAvTCMD — Canada Soccer (@CanadaSoccerEN) November 21, 2023

What time does Canada vs Jamaica kick-off?

This CONCACAF Nations League quarterfinal second leg at BMO Stadium kicks off on Tuesday, November 21 at 7:30 p.m. local time in Toronto.

Here's how that time translates across the North American regions:

Kickoff time Eastern Time 7:30 p.m. Central Time 6:30 p.m. Mountain Time 5:30 p.m. Pacific Time 4:30 p.m.

Canada vs Jamaica projected lineups & team news

Canada interim head coach Mauro Biello deployed a 4-4-2 against Jamaica in the first leg on the road, but expect him to bring back their more-utilized
three-defender system.
</item 47>

<item 48>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
🔚 pic.twitter.com/jSis5C72tj — Concacaf Nations League (@CNationsLeague) November 18, 2023

How can Canada qualify for the Copa America 2024?

The Rouges' task is now ostensibly straightforward: avoid defeat against Jamaica and they will be competing alongside the likes of reigning champions Argentina
at the Copa America in the US when it starts in June.

Jamaica have never won in Canada, although they showed enough here — in sunshine, mercifully, following the postponement of the game in torrential conditions
the previous night — to suggest they could spring an upset.

Their task will be made harder by the probable absence of Michail Antonio, while Bailey could not match speed and timing with accurate finishes when presented
with good early chances.

West Ham United forward Antonio immediately signalled for treatment before limping down the tunnel with a possible hamstring injury during the first half.

Reaction from Steven Vitoria:
</item 48>

<item 49>
Gio Reyna looks good in start for USMNT vs. Germany, but those involved in the finish are punished in 3-1 defeat (Sporting News, 2023-10-14T23:41:07+00:00)
are likely to play between now and the 2026 World Cup here in North America, and so it was viewed by coach Gregg Berhalter as a significant opportunity to learn
about his team. And what was learned, above all, was there needs to be an alternative approach to the midfield for whenever Tyler Adams is unavailable to play.

Adams is the one proven defensive midfielder — a No. 6, as they call it in soccer jargon — on the USMNT roster. He has been absent from the national team since
injuring his hamstring in the spring, and it’s possible now he’ll need a second surgery to address the issue.

The decision about how to replace him in the lineup was rather simple. It always was the plan for Reyna to play roughly half this game, and the obvious choice
in that circumstance, given the sometimes ridiculous controversy that developed from Reyna’s reserve role at the World Cup, was to have him start.
</item 49>

<item 50>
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
</item 50>

<item 51>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
The ousted Nations League quarterfinalists will compete for two more qualification spots, and the calibre of teams in those playoffs is likely to be weaker,
with the USA looking almost certain not to need that route following their 3-0 first-leg win over Trinidad and Tobago.

Eustaquio's first international goal since 2021 also ended Canada's run of two consecutive defeats and gave them a second win in seven matches.

Reaction from Milan Borjan:



"It feels amazing. What the boys did today, in this heat and on this pitch, is unbelievable. We need to come out again and show the brotherhood in Toronto. We
need a full stadium there to give us that support."
</item 51>

<item 52>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
Here's how Canada start...

1 hour 20 mins to kickoff: A reminder that the winners of this tie will qualify for the 2024 Copa America. They'll have another shot at doing so, though, if
they lose, because the losing quarterfinalists play each other for two remaining slots at the tournament.

1 hour 40 mins to kickoff: The conditions this morning in Jamaica are more promising, if the hosts' latest post on social media is any measure...

Good Morning Jamaica. Just a reminder kick off is at 10:30am.



Come out and cheer on our Boyz.



All patrons who bought tickets will be allowed to enter the Grandstand only.
</item 52>

<item 53>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
Cheering scenes.

The official attendance is a little more than 3,500.

79 mins: Jamaica 1-1 Canada

Alphonso Davies shows some invention for Canada on the left, but the ball ends up in Andre Blake's arms.

76 mins: Jamaica 1-1 Canada

Leon Bailey is booked for an altercation with his marker. It's been a while since we've had a clear chance in this game – settle for a draw all-round?

73 mins: Jamaica 1-1 Canada

It's drinks break time. Canada emerged the stronger following the first-half drinks break...

70 mins: Jamaica 1-1 Canada

Canada have never lost at home to Jamaica, so you suspect they'll be satisfied with this result. Their opponents have shown enough to suggest they could spring
a surprise in the return game, though.

67 mins: Jamaica 1-1 Canada

A Canada substitution we could have mentioned...

SUBSTITUTION 🔁
</item 53>

<item 54>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
Mark-Anthony Kaye is coming on for Ismaël Koné.#CANMNT pic.twitter.com/sljhsLwnT8 — Canada Soccer (@CanadaSoccerEN) November 18, 2023

64 mins: Jamaica 1-1 Canada

Jamaica have a freekick beyond the halfway line. As usual, they send a string of players towards the penalty area. Milan Borjan catches the cross.

61 mins: Jamaica 1-1 Canada

Stephen Eustáquio's freekick doesn't create a great deal of danger. Canada have only won one of their last 11 visits to Jamaica, and that record won't improve
unless they can do better than that from opportunities.

60 mins: Jamaica 1-1 Canada

Canada have a freekick just outside the edge of the Jamaica penalty area on the left. This is promising. Andre Blake stands at his near post and directs some of
his team-mates.
</item 54>

<item 55>
USA vs Germany player ratings: USMNT defensive errors blight positive performance by Pulisic, Weah (Sporting News, 2023-10-14T22:46:31+00:00)
The Sporting News reviews how each USMNT player performed across the 90 minutes.

MORE: Recap the 3-1 defeat for the USMNT against Germany in Hartford

USA player ratings vs Germany

USA starting lineup (4-3-3, right to left): 1. Turner (GK) — 19. Scally, 4. Richards (Carter-Vickers, 66'), 13. Ream, 2. Dest — 7. Reyna (de la Torre, 46'), 6.
Musah, 8. McKennie (Cardoso, 75') — 21. Weah (Aaronson, 66'), 20. Balogun (Pepi, 66'), 10. Pulisic (Paredes, 75').
</item 55>

<item 56>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
Revisiting the NBA caricature back in time, the New York Knicks became the first all-Black team in 1979. But their fans made their disapproval very apparent.
“It wasn’t so much New York attitudes, but fans around the league let you know how they felt about you as an opponent and as a Black man as well,” Knicks star
Earl Monroe told Newsday.

USA Today via Reuters May 15, 2021; San Antonio, Texas, USA; Phoenix Suns forward Torrey Craig (12) and San Antonio Spurs forward Keldon Johnson (3) fight for
loose ball as Suns guards Devin Booker (1) and Chris Paul (3) look on in the third quarterat AT&T Center. Mandatory Credit: Scott Wachter-USA TODAY Sports

We could list out all the scandals, fights, and controversies here, but you get the idea.
</item 56>

<item 57>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
We need a full stadium there to give us that support." #CANMNT pic.twitter.com/lwuD0qLvp2 — Canada Soccer (@CanadaSoccerEN) November 18, 2023

The Sporting News followed the rescheduled Jamaica vs Canada match live, providing updates below

Jamaica vs Canada updates from rescheduled CONCACAF Nations League match

Fulltime: Jamaica 1-2 Canada

Canada will reach Copa America 2024 if they preserve their unbeaten record at home to Jamaica on Wednesday!

The hosts are a little unfortunate, having scored an equaliser and held out until five minutes from time, but they now face a huge task to reach the semifinals.

90 mins: Jamaica 1-2 Canada

Good news for Jamaica: there will be six minutes of added time.

87 mins: Jamaica 1-2 Canada

It's been 35 years since Canada have won in Jamaica.
</item 57>

<item 58>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
ET (7:30 a.m. PT) tomorrow morning .

Nothing else was announced as far as what should happen if the pitch remains water logged. That means one of two things: either the federations haven't sorted
that out yet, or they are looking to keep that in-house as not to risk publicly announce plans for something that never ends up happening.

Here's to hoping that won't be necessary anyways, and tomorrow morning's kickoff can proceed as planned!

UPDATE (8:25 p.m. ET): **GAME POSTPONED UNTIL TOMORROW**

The match has been called off for the evening, and they will try again tomorrow. Journalists have announced that the match has been pushed back until 10:30 a.m.
ET / 7:30 a.m. PT. No official word from the federation yet, but this seems as concrete as ever.

They tried to wait it out tonight, but it just wasn't to be.
</item 58>

<item 59>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
46 mins: Jamaica 0-1 Canada

Jamaica restart the action!

Halftime: Jamaica 0-1 Canada

It wasn't all plain sailing for Canada - especially when Leon Bailey struck a post with a shot - but they are good value for their lead after having 11 of the
16 attempts at goal during that half and four of the five on target.

This would be an excellent result for their prospects of qualifying for Copa America 2024, with the home leg to come for them.

45 mins +2: GOAL – Jamaica 0-1 Canada (Jonathan David)

Canada take the lead! Cyle Larin responds to a bouncing ball inside the box by turning smartly to befuddle his two markers, then scythes a low delivery across
the face of goal.

Jonathan David gratefully gobbles up the opportunity, tapping in at the far post!

Watch:

Jonathan David lights up the scoreboard for Canada!
</item 59>

<item 60>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
🎥: @onesoccer pic.twitter.com/XzBldBSXfX — Canada Soccer (@CanadaSoccerEN) November 17, 2023

2 hours to kickoff: While the Canadian federation is reeling from the departure of John Herdman, one player is happy to see change happen at the top. Central
midfielder Mark-Anthony Kaye had been left out of multiple squads towards the end of Herdman's tenure, and he believes his relationship with the former Canada
head coach was the reason.

Me and John had some really tough conversations where he blatantly told me I wasn’t good enough to be part of the team. That was hard for me to accept,” Kaye
said to Sportsnet, after also posting to social media an honest self-reflection following his New England Revolution's elimination from the MLS playoffs a week
ago.

Heartfelt post by Mark-Anthony Kaye.
</item 60>

<item 61>
USA squad for October friendlies 2023: USMNT roster for friendly matches vs Germany, Ghana (Sporting News, 2023-10-04T22:42:00+00:00)
Also missing is Antonee Robinson, who Gregg Berhalter said is dealing with a sports hernia, and while he played through it last camp and recently for his club,
it's affecting him and therefore rest is the best option here.

Johnny Cardoso had to pull out of the September camp due to an ankle injury, but he has returned to action with Brazilian club Internacional, indicating a
return to fitness, and has been included on the squad.

With Adams injured, there has been some noise on social media calling for Heidenheim midfielder Lennard Maloney to be brought into the squad in October, and he
was given the call-up here. The 23-year-old was born in Berlin to an American father, appearing for the U.S. at the U-20 level in the past and stating his
desire to reach the USMNT senior squad.

MORE: All players in U.S.
</item 61>

<item 62>
USA vs Germany player ratings: USMNT defensive errors blight positive performance by Pulisic, Weah (Sporting News, 2023-10-14T22:46:31+00:00)
Pulisic (Paredes, 75').

GK: Matt Turner — 8

The only goal Matt Turner conceded in the first half came on a play Turner initially saved, before being slammed home by Ilkay Gundogan as the rest of the U.S.
defense just stood there and watched.

Turner made a host of excellent saves, and while Germany certainly didn't dazzle in the finishing department, he was a critical part of the U.S. performance as
the defense melted in front of him. The second half was overwhelming for the U.S. back line, and Turner had little answer for the waves of pressure, but he
still made a number of good stops, particularly just after the break with the game still level.

A quality performance from the U.S. goalkeeper, although he could have done better to help marshal a totally scattered defensive line.

Matt Turner says no ❌



Watch USA vs.
</item 62>

<item 63>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
FC Cincinnati are otherwise light on availability concerns, with only a leg injury for Arquimides Ordonez and a long-term injury to young midfielder Stiven
Jimenez to worry about.

Talisman forward Luciano Acosta was partially rested midweek, coming off the bench to score the team's only goal against the Red Bulls in 32 minutes of play, so
he is ready to go as he chases the league's Golden Boot award. Also rested midweek was Alvaro Barreal who leads the team in minutes and also logged just 32 of
them on Wednesday.

FC Cincinnati starting lineup (5-3-2): Celentano (GK) — Arias, Hagglund, Miazga, Murphy, Barreal — Nwobodo, Acosta, Moreno — Vazquez, Santos.

FC Cincinnati subs (9): Kann (GK), Kubo, Mosquera, Angulo, Badji, Pinto, Halsey, Valenzuela, Boupendza.
</item 63>

<item 64>
Canada vs Jamaica live score, updates, highlights, result from CONCACAF Nations League quarterfinal second leg (Sporting News, 2023-11-21T22:35:30+00:00)
Can Jamaica strike early or will it be a Canadian cruise?

Halftime: Canada 1-0 Jamaica, 3-1 aggregate

It's been relatively smooth sailing for the Canadians with a single goal giving them a two-goal aggregate advantage. It could have been more goals if it wasn't
for the heroics of Andre Blake. Jamaica are going to need a miracle in the second half. One goal could make the home side nervous.

45 mins: Canada 1-0 Jamaica, 3-1 aggregate

Two minutes of time added on.

45 mins: Canada 1-0 Jamaica, 3-1 aggregate

Wow. Oh so close for Jamaica. Gray cuts in from the left. Delivers a delicious ball through the six-yard box but Nicholson can't quite get his head on the ball.
Inches away from connection there.

43 mins: Canada 1-0 Jamaica, 3-1 aggregate

Jamaica need to get to half-time.
</item 64>

<item 65>
Gio Reyna looks good in start for USMNT vs. Germany, but those involved in the finish are punished in 3-1 defeat (Sporting News, 2023-10-14T23:41:07+00:00)
“I think he played a good game, showed his quality. I think everyone in the first half played well. So it was good to see him, good to have him on the field.”

It was not good to not have him on the field, because the collapse from a 1-1 halftime tie not only followed Reyna’s departure, but probably was connected. The
U.S. was able to threaten the opposing goal enough with Reyna on the field to cause the opposition to concern itself with defending more often than it
preferred. Replacement Luca de la Torre dulled the attack and did nothing to dissuade Germany’s rampage toward the American net.

There was plenty of blame to be shared on the goals by Niclas Fullkrug in the 58th minute and Jamal Musiala three minutes later.
</item 65>

<item 66>
Canada vs Jamaica live score, updates, highlights, result from CONCACAF Nations League quarterfinal second leg (Sporting News, 2023-11-21T22:35:30+00:00)
Canada look the more dangerous team with Jamaica threatening sporadically.

15 mins: Canada 0-0 Jamaica, 2-1 aggregate

Another save from Blake. This one might be the pick of the bunch. David pokes the ball to Larin in the six-yard box, but his low shot hits the body of Blake,
who is in the right position once again. Only looks like a matter of time until Canada open the scoring.

12 mins: Canada 0-0 Jamaica, 2-1 aggregate

Buchanan plays a lovely ball over the top to Larin. The Canadian striker is through on goal. He muscles his way through but the shot is saved by Blake.
Belatedly, the assistant referee raises his flag for offside on Larin's initial run.

9 mins: Canada 0-0 Jamaica, 2-1 aggregate

What a save from Andre Blake. Keeps Jamaica in touch in the tie.
</item 66>

<item 67>
USA squad for October friendlies 2023: USMNT roster for friendly matches vs Germany, Ghana (Sporting News, 2023-10-04T22:42:00+00:00)
0 MID Gio Reyna Borussia Dortmund (GER) 20 4 MID Malik Tillman PSV Eindhoven (NED) 6 0 FWD Brenden Aaronson Union Berlin (GER) 34 8 FWD Folarin Balogun Arsenal
(ENG) 4 2 FWD Ricardo Pepi PSV Eindhoven (NED) 18 9 FWD Christian Pulisic AC Milan (ITA) 62 26 FWD Tim Weah Juventus (ITA) 33 5 FWD Alex Zendejas Club America
(MEX) 7 1

Tyler Adams, Antonee Robinson injured for October camp

Gregg Berhalter largely has the entire first-choice player pool available for selection, with only a few injuries to work around.

There is one notable absence, as captain Tyler Adams remains sidelined with a frustrating long-term hamstring injury.
</item 67>

<item 68>
Gio Reyna looks good in start for USMNT vs. Germany, but those involved in the finish are punished in 3-1 defeat (Sporting News, 2023-10-14T23:41:07+00:00)
Even if one can argue he has the skill set to succeed at the No. 6, he did not appear comfortable transitioning on short notice.

MORE: USA vs. Germany player ratings

“Tyler’s a great player. It’s not nice to talk about guys that aren't here, though,” Berhalter told reporters afterward. “I’d rather talk about the guys that
are on the field.”

He didn’t, though, relative to how this group filled Adams’ huge vacancy. He was pleased to talk about the pressure the USMNT applied in the first half,
including a ball played over the top of Germany’s defense to Pulisic early in the game that was stopped by an offside call both player and coach disputed, and
Pulisic’s brilliant goal in the 27th minute that involved him driving to his right and blasting a curving shot while four defenders converged and ace goalkeeper
Marc-Andre Ter Stegen watched it sail into the upper righthand corner.
</item 68>

<item 69>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
UK and Australia: The match is available to stream via CONCACAF's Go app and YouTube channel.

MORE: MLS Cup playoffs schedule

Jamaica vs Canada betting odds & lines
</item 69>

<item 70>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
Update from Concacaf: KO time has been pushed back another hour. Will not kickoff before 9 pm ET tonight. https://t.co/YhPriTlvt7 — Canada Soccer
(@CanadaSoccerEN) November 18, 2023

1 hour to potential kickoff: There seems to be some positivity around this game taking place. The rain has tapered significantly, prompting some Jamaica fans to
take to their seats in celebration. Could we have a game tonight after all?

Despite it all, the vibes are still good here in Jamaica! 🤣 pic.twitter.com/z9uCZaKhFs — Canada Soccer (@CanadaSoccerEN) November 18, 2023

1 hour 30 minutes to potential kick: Some are speculating that, since the rain could taper off by 8 p.m. ET, that this match could indeed be played, just at a
significantly delayed kickoff time, such as 9 p.m. ET.
</item 70>

<item 71>
USA vs Germany player ratings: USMNT defensive errors blight positive performance by Pulisic, Weah (Sporting News, 2023-10-14T22:46:31+00:00)
He was constantly unsure of where he should be as Germany built forward with incisive pace, and he was one of many U.S. players caught unaware on the first-half
Ilkay Gundogan goal.

McKennie didn't put a first-half pass wrong, going 18/18 before the break and 28/30 overall, but his positioning was all wrong out of possession. McKennie was a
sieve as the U.S. midfield was invisible defensively, leaving their defenders completely unshielded, particularly at the top of the penalty area.

It was only a matter of time before the floodgates opened, and that they did after halftime. McKennie was eventually withdrawn in what felt like one of Gregg
Berhalter's only tactical substitutions of the match.
</item 71>

<item 72>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
Andre Blake stands at his near post and directs some of his team-mates.

57 mins: Jamaica 1-1 Canada

Referee Mary Penso checked the pitchside monitor and agreed with Shamar Nicholson's protestations that the goal should have counted.

That goal came about because of a quick piece of thinking from Daniel Johnson, directing a freekick on to Shamar Nicholson's run while Canada appeared to have
switched off.

Watch:

It’s 1-1! Shamar Nicholson levels 🔥🇯🇲 pic.twitter.com/5CgCdKi6Lo — Concacaf Nations League (@CNationsLeague) November 18, 2023

56 mins: GOAL – Jamaica 1-1 Canada (Shamar Nicholson)

Jamaica have the ball in the net after Shamar Nicholson bursts onto a pass inside the penalty area and produces a cool, low finish!

The visiting bench celebrate but their exuberance is cooled by an offside flag going up.
</item 72>

<item 73>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
Now would be a great time to end that run and put them within touching distance of Copa America.

85 mins: GOAL – Jamaica 1-2 Canada (Stephen Eustaquio)

Is that a huge goal for Canada?

Richie Laryea charges clear on the right, approaches the penalty area and cuts a perceptive low pass back into the path of the onrushing, unmarked Stephen
Eustaquio, who slots in!

Watch:

Stephen Eustaquio at 85' scores a game-changer for Canada! 😱 pic.twitter.com/fWVK4mOplG — Concacaf Nations League (@CNationsLeague) November 18, 2023

82 mins: Jamaica 1-1 Canada

There's some choreographed dancing going on in the stands involving fans in green shirts carrying yellow pompoms. Cheering scenes.

The official attendance is a little more than 3,500.
</item 73>

<item 74>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
You will need a rowboat. 🚣 https://t.co/f66tH6lK3w pic.twitter.com/QvZZCIeI69 — Canada Soccer (@CanadaSoccerEN) November 17, 2023

1 hour 30 mins to kick: Copa America qualification is on the line for both these teams across the two quarterfinal legs. Advancement to the CONCACAF Nations
League semifinals is enough to book a place in next summer's competition.

The defeated team can, however, still qualify if they win their subsequent playoff matchup with another quarterfinal loser, which takes place in March. Still,
that's a tense and difficult prospect, and both sides will with to avoid that precarious situation, as missing out on the Copa America would be a monumental
disappointment for both Canada and Mexico.

HERE WE GO CANADA 🇨🇦⚔️
</item 74>

<item 75>
Gio Reyna looks good in start for USMNT vs. Germany, but those involved in the finish are punished in 3-1 defeat (Sporting News, 2023-10-14T23:41:07+00:00)
Gio Reyna looked sharp in the starting lineup for the United States men’s national team, in all the ways a young man can: his unyielding energy, his surprising
eagerness to cover the whole of the midfield, the periodic flashes of skill when the opportunity presented itself, even the bleach-blond hair that allowed
viewers to spot him in an instant.

There was one substantial element missing from his performance, though, in an immense friendly Saturday against Germany: being able to endure from starting to
finishing.

It was kind of like that for the USMNT as a whole, as they blew an early lead and fell, 3-1, in East Hartford, Conn.

MORE: USMNT undone by errors in loss to Germany

It is quite possible this was the most challenging friendly the U.S.
</item 75>

<item 76>
USA vs Germany player ratings: USMNT defensive errors blight positive performance by Pulisic, Weah (Sporting News, 2023-10-14T22:46:31+00:00)
Christian Pulisic with an absolute banger 🚀



Watch USA vs. Germany live on TNT or Max 📺 pic.twitter.com/G7t6KxLjFO — B/R Football (@brfootball) October 14, 2023

Player ratings for USMNT substitutes vs Germany

45th min: Luca de la Torre — 5

Brought on to replace Gio Reyna at halftime, Luca de la Torre was unable to stem the German tide, despite being a more defensive-minded option than Reyna in
what should have been a swap to shore up the midfield.

65th min: Cameron Carter-Vickers — 7

With Tim Ream and even Chris Richards struggling at various stages in this match, Cameron Carter-Vickers remains a top-tier center-back in this U.S. player pool
and a clear starter when healthy. He came off the bench due to his recent hamstring troubles, but was stout in his 25 minutes of action.
</item 76>

<item 77>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
“I will commit to being the catalyst that will set the tone for our group for every game, to help restore our club to where it deserves to be, I am confident of
that. We will be back and better.”#NERevs pic.twitter.com/A0mVyGdaAZ — Seth (@SethMan31) November 10, 2023

Jamaica vs Canada lineups & team news

Jamaica manager Hallgrimsson also described his side as being on a mission, but they faced it without New York Red Bulls forward Cory Burke because of a groin
problem.

Karoy Anderson, who plays for English club Charlton Athletic, was called up for the first time. "I was just shocked," the midfielder told the Addicks' website.
"I was looking at it for a long time just taking it in and I told my mum and she started crying."
</item 77>

<item 78>
Canada vs Jamaica live score, updates, highlights, result from CONCACAF Nations League quarterfinal second leg (Sporting News, 2023-11-21T22:35:30+00:00)
It appeared as if Canada had weathered the storm until first-leg hero Stephen Eustaquio's handball in the box allowed De Cordova-Reid to score the winning
penalty with 12 minutes of regulation to play.

Jamaica managed to hold on through nine minutes of stoppage time, despite Gray being given a second yellow card for dissent on 84 minutes.

Canada vs Jamaica live updates, highlights, commentary

Fulltime: Canada 2-3 Jamaica, 4-4 aggregate

Jamaica's first-ever win on Canadian soil sees them advance by away goals to the CONCACAF Nations League semi-final and Copa America 2024. Extraordinary.

95 mins: Canada 2-3 Jamaica, 4-4 aggregate

Canada doing all the attacking but the Jamaican defence is well-organised. Hoilett blasts a shot well over the bar from outside the box.
</item 78>

<item 79>
USA squad for October friendlies 2023: USMNT roster for friendly matches vs Germany, Ghana (Sporting News, 2023-10-04T22:42:00+00:00)
He was initially injured while playing for Leeds United back in March, and while he had finally recovered to make his Bournemouth debut in the EFL Cup in late
September, he played just 20 minutes off the bench before suffering a setback, sidelined again for the foreseeable future.

Gio Reyna has returned from his leg fracture and is called in for the first time under Berhalter since their falling out at the 2022 World Cup. Also included is
defender Cameron Carter-Vickers who only just made his debut for Celtic this season thanks to a hamstring injury. On the heels of that return just before the
international break, he is called in.

Goalkeepers Zack Steffen and Sean Johnson remain out of action due to injuries. Additionally, Josh Sargent is sidelined with a long-term ankle injury, while
Daryl Dike is also out after tearing his Achilles.
</item 79>

<item 80>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
It's possible for them to cancel the first leg and simply play the second leg in Canada, but the teams would have to agree to that. It would put Jamaica at a
serious disadvantage in a matchup with significant ramifications — Copa America qualification — on the line.

1 hour to potential kickoff: There is still no update on whether this game will take place tonight, or if so, what time. At least the players are keeping
themselves loose as they wait for the weather to lighten up!

Keeping warm in the hallway 👊 pic.twitter.com/COjBxNgQ8z — Canada Soccer (@CanadaSoccerEN) November 18, 2023

1 hour 15 mins to potential kick: Uh oh. More rain has struck in Kingston, leaving this match in even further limbo.

1 hour 30 mins to potential kick: No updates have been released since the previous delay. Lineups have yet to be announced with the viability of the match still
in flux.
</item 80>

<item 81>
Canada vs Jamaica live score, updates, highlights, result from CONCACAF Nations League quarterfinal second leg (Sporting News, 2023-11-21T22:35:30+00:00)
Antonio was replaced by Salernitana striker Trivante Stewart, but he struggled and was himself withdrawn in the 81st minute. Demarai Gray could step in, but he
himself is struggling for fitness, and while he remains with the team he was not part of the first leg matchday squad. Another option is Colorado Switchbacks
forward Romario Williams, who scored 15 goals in 29 USL Championship matches this season.

Other injuries for Jamaica to contend with include Cory Burke and Amari'i Bell, who both miss out on this international window.

Jamaica projected starting lineup (4-3-3): Blake (GK) — Leigh, Bernard, Pinnock, Lembikisa — Latibeaudiere, D. Johnson, Bailey — Reid, Nicholson, R. Williams.
</item 81>

<item 82>
Canada vs Jamaica live score, updates, highlights, result from CONCACAF Nations League quarterfinal second leg (Sporting News, 2023-11-21T22:35:30+00:00)
A second goal from Canada would end this tie. Davies threatens down the left once again but is flagged for offside.

37 mins: Canada 1-0 Jamaica, 3-1 aggregate

Eustaquiao swings the free kick into the back post and Miller just can't get his head to it. That was nearly a perfect delivery. It feels like a second goal is
coming.

35 mins: Canada 1-0 Jamaica, 3-1 aggregate

Canada look dangerous on the break. Davies breaks down the left. He drills a low ball through the penalty box but it deflects off a defender's legs and bounces
to safety. Jamaica have to be wary or this match will be over shortly.

31 mins: Canada 1-0 Jamaica, 3-1 aggregate

Gray plays the ball across the six-yard box, Bailey stabs the ball on goal but it's straight into the arms of Borjan.
</item 82>

<item 83>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
Lineups have yet to be announced with the viability of the match still in flux. Here's a reminder of what this match means from a tangible competitive
standpoint, whether it should be played tonight or on a future date.

A reminder of what's on the line for #CANMNT tonight! ⬇️pic.twitter.com/sVfKRZHXMl — Canada Soccer (@CanadaSoccerEN) November 17, 2023

50 mins 1 hour 50 mins to potential kick: **Kickoff has been pushed back another hour**

This was the update we expected, as Canada Soccer have announced that the match will not kick off before at least 9 p.m. ET. However, it does appear more and
more likely that a game will indeed take place tonight. Will it clear up enough to create a playable surface, or has there been too much rain to proceed safely?
We'll find out soon.

Update from Concacaf: KO time has been pushed back another hour.
</item 83>

<item 84>
Canada vs Jamaica live score, updates, highlights, result from CONCACAF Nations League quarterfinal second leg (Sporting News, 2023-11-21T22:35:30+00:00)
It's a cold, wet, windy night here.

Canada vs Jamaica: Pre-match commentary, analysis, stats, and more

10 min until kickoff: We are edging closer to the start of this match. Can Jamaica overturn a one-goal aggregate deficit on the road?

30 min until kickoff: Jamaica have selected their starting lineup, with Demarai Gray starting as striker in place of the injured Antonio. Leon Bailey and Bobby
De Cordova-Reid start on the wings.

60 min until kickoff: The first XI has been released for Canada. Alphonso Davies and Jonathan David start for the home side.

90 min until kickoff: Jamaica will be without West Ham striker Michail Antonio, who suffered an ACL injury in the first leg.

2 hours until kickoff: Welcome to tonight's coverage of the CONCACAF Nations League quarterfinal between Canada and Jamaica in Toronto.
</item 84>

<item 85>
Canada vs Jamaica live score, updates, highlights, result from CONCACAF Nations League quarterfinal second leg (Sporting News, 2023-11-21T22:35:30+00:00)
Jamaica's first-ever victory on Canadian soil has seen the Reggae Boyz fight back to reach the CONCACAF Nations League semifinal and qualify for Copa America
2024.

A 3-2 win in the second leg at BMO Field in Toronto allowed Jamaica to progress on away goals after a 4-4 aggregate tie across the two legs.

After Canada opened the scoring through Alphonso Davies they held a comfortable 3-1 aggregate lead, but that advantage eroded in 15 second-half minutes as
Jamaican striker Shamar Nicholson scored a brace, before Fulham attacker Bobby De Cordova-Reid converted the penalty that sealed progression.

Canada will now have to defeat Trinidad and Tobago in a one-off playoff in March to reach the Copa America 2024 tournament to be hosted in the U.S.

MORE: Highlights, recap of Canada's narrow win in the first leg

The Sporting News followed the Canada vs. Jamaica match live, providing score updates, commentary and highlights as they happened.
</item 85>

<item 86>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
1 hour to kickoff: With lineups still yet to be released, let's take a look at one player who is, in fact, an MVP candidate for this year.

FC Cincinnati forward Luciano Acosta is one back of Denis Bouanga for the MLS goal scoring lead with two matches left, sitting on 16 for the year. With 13
assists alongside that, his 29 total goal contributions are best in the league, above the 27 of Thiago Almada and 25 of Hany Mukhtar. Acosta ranks as the
second-highest rated player by WhoScored this season across all of Major League Soccer.

You wonder if he's going to be rested tonight with the Supporters' Shield and No. 1 seed locked up. It would be devastating for him to be injured in a
meaningless game, regardless of the opponent.

"Luciano Acosta's the MVP... He's been an unbelievable player for us this year."
</item 86>

<item 87>
Argentina vs Paraguay live score, result, updates, highlights from CONMEBOL World Cup qualifying (Sporting News, 2023-10-12T23:22:00+00:00)
Y Julián es muy molesto. Corre y marca. Son dos grandes 9".



🗣️ Mario Kempes, en @TyCSports. pic.twitter.com/SIFzdIfrM9 — TR SPORTS ®️ (@trsports_) October 11, 2023

Argentina vs Paraguay starting lineups & team news

Argentina head coach Lionel Scaloni named a bloated 36-man squad for the matches against Paraguay and Peru this month, but Angel Di Maria, Paulo Dybala, and
Juan Foyth were forced to withdraw due to injury. Lisandro Martinez is also unavailable after having to undergo another foot operation.

Now that Inter Miami's playoff run is officially over, Argentina can feel a little better about deploying Lionel Messi at full 90-minute use despite his recent
fitness issues, knowing his club season is nearly over and he'll have months of rest upcoming.
</item 87>

<item 88>
Gio Reyna looks good in start for USMNT vs. Germany, but those involved in the finish are punished in 3-1 defeat (Sporting News, 2023-10-14T23:41:07+00:00)
The decision about how to replace Adams in the formation was complex — too much so to be resolved in one afternoon.

Reyna was exceptional throughout the first half: less influential than he might have been if given greater access to the ball but evincing a welcome taste for
covering ground to become helpful on defense or to retrieve the ball and launch an attack. Weston McKennie was his typical self, particularly when he could
connect with star winger Christian Pulisic along the left side.

Young Yunus Musah was deployed in the defensive midfield role, and it did not work. Whenever Germany were able to quell an American surge in the first half and
regain possession, they plowed with ease through through the center of the park. He is elite at maintaining possession when operating as a box-to-box
midfielder, and lately his club play, with Pulisic at AC Milan, has seen Musah in more of an attacking role.
</item 88>

<item 89>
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
</item 89>

<item 90>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
24 mins: Jamaica 0-0 Canada

Substitute Trivante Stewart turns and tries his luck from distance for Jamaica, to no avail.

These sides are yet to find their range yet.

21 mins: Jamaica 0-0 Canada

Ismael Kone sends a fierce shot from outside the penalty area wide for Canada.

Trivante Stewart has replaced Jamaica's Michail Antonio, who limped off a few minutes ago.

18 mins: Jamaica 0-0 Canada

Bad news for West Ham United fans: Michail Antonio is down for an extended period of time and asks to be substituted.

He eventually rises to his feet and hobbles down the tunnel, accompanied by medical staff. Speculatively, that could be a hamstring issue.

15 mins: Jamaica 0-0 Canada

Leon Bailey should have scored for Jamaica again! An aerial ball down the flank bounces kindly for the Aston Villa attacker inside the penalty area on the left,
deceiving Steven Vitoria.
</item 90>

<item 91>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
The Reggae Boyz went closest before David broke the deadlock, Aston Villa attacker Leon Bailey hitting the post with a shot from Bobby Decordova-Reid's corner.

Nicholson was aghast when his finish was initially ruled out for offside, only for a VAR intervention and pitchside monitor check by referee Mary Penso to
justify Jamaica's celebrations in their technical area.

The Spartak Moscow forward had raced on to Daniel Johnson's quickly taken freekick and converted coolly to give Jamaica hope of extending their unbeaten run to
six matches.

As well as a Copa America berth, the winners in three days' time will advance to the semifinals of the Nations League, where their opponents will be one of
fellow quarterfinalists the USA, Trinidad and Tobago, Honduras, Mexico, Costa Rica and Panama.

FULL TIME: @CanadaSoccerEN 🇨🇦 defeats Jamaica in the first leg of the #CNL Quarter-Finals!
</item 91>

<item 92>
What USMNT can expect from Julian Nagelsmann, Germany in first match for new manager (Sporting News, 2023-10-06T20:56:33+00:00)
Nagelsmann's dismissal at Bayern Munich came as a shock to much of the European football landscape, as the club had performed exceptionally in the Champions
League and was still very much in the title race, sitting just a point behind Dortmund. Now, with a chance for redemption at the helm of the national team,
Nagelsmann will see his time begin with a friendly against the United States.

MORE: A look at the 23-man squad for Gregg Berhalter as USMNT play Germany & Ghana

Germany squad, players for USA friendly

Julian Nagelsmann will be very familiar with much of the 26-man German national team squad, as five players hail from his former club Bayern Munich, including
critical midfield duo Josh Kimmich and Leon Goretzka, who were instrumental in his setup at Allianz Arena.
</item 92>

<item 93>
USA vs Germany player ratings: USMNT defensive errors blight positive performance by Pulisic, Weah (Sporting News, 2023-10-14T22:46:31+00:00)
If the U.S. had profited more from his attacking presence the narrative around his performance might be different, but with the story of the match focused on
the defensive errors, Dest is a guilty party.

CM: Yunus Musah — 6

Another player who did well in possession but struggled defensively, Yunus Musah dazzled at times on the ball but was beaten on the first Germany goal by
whiffing with his slide.

Musah's nutmeg of Florian Wirtz was a highlight moment of the match, and he was active on both ends of the pitch. Yet a few bad giveaways or defensive moments
betrayed his usual stoutness in the middle of the pitch. Overall, the mistakes didn't take away from his performance quite as much as Dest's, but they were
still concerning.

CM: Weston McKennie — 4

Other than a pair of critical blocks right before halftime, Weston McKennie was a mess through the first 45 minutes.
</item 93>

<item 94>
What USMNT can expect from Julian Nagelsmann, Germany in first match for new manager (Sporting News, 2023-10-06T20:56:33+00:00)
German national team squad for USA, Mexico friendlies

Pos Player Club Caps Goals GK Oliver Baumann Hoffenheim 0 0 GK Bernd Leno Fulham (ENG) 9 0 GK Marc-Andre ter Stegen Barcelona (SPA) 36 0 GK Kevin Trapp
Eintracht Frankfurt 7 0 DEF Robin Gosens Union Berlin 18 2 DEF Mats Hummels Borussia Dortmund 76 5 DEF David Raum RB Leipzig 18 0 DEF Antonio Rudiger Real
Madrid 62 2 DEF Niklas Sule Borussia Dortmund 47 1 DEF Jonathan Tah Bayer Leverkusen 17 0 DEF Malick Thiaw AC Milan (ITA) 2 0 MID Robert Andrich Bayer
Leverkusen 0 0 MID Julian Brandt Borussia Dortmund 44 3 MID Chris Fuhrich VfB Stuttgart 0 0 MID Leon Goretzka Bayern Munich 53 14 MID Pascal Gross Brighton
(ENG) 2 0 MID Ilkay Gundogan Barcelona
</item 94>

<item 95>
What USMNT can expect from Julian Nagelsmann, Germany in first match for new manager (Sporting News, 2023-10-06T20:56:33+00:00)
There's a choice for Nagelsmann to make up front, as Niklas Fullkrug has been prolific in his short national team stint, but Thomas Muller is an experienced
veteran who is still performing at a high level.

Injuries for Nagelsmann to work around include Serge Gnabry who is out with a broken arm, and Timo Werner who has been touch and go at RB Leipzig with a back
problem.

Germany predicted starting lineup vs. USA (4-2-3-1): ter Stegen (GK) — Kimmich, Rudiger, Sule, Raum — Gundogan, Goretzka — Sane, Musiala, Brandt — Fullkrug.

Germany second-choice lineup (4-2-3-1): Leno (GK) — Gross, Tah, Thiaw, Gosens — Andrich, Kimmich — Hoffman, Wirtz, Fuhrich — Muller.

German national team squad for USA, Mexico friendlies

Pos Player Club Caps Goals GK
</item 95>

<item 96>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
Canada took a major step towards Copa America 2024 qualification as Stephen Eustaquio's 85th-minute strike gave them victory in their CONCACAF Nations League
quarterfinal first leg and a first win in Jamaica for 35 years.

Porto midfielder Eustaquio slotted in from Richie Laryea's surging run and low delivery, restoring the lead Canada had initially established through Jonathan
David during first-half added time.

Shamar Nicholson fired in Jamaica's equaliser 13 minutes after the break but their opponents will seal their place at Copa America if they avoid defeat in the
second leg at Ontario's BMO Field on Tuesday.
</item 96>

<item 97>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
Watch:

Jonathan David lights up the scoreboard for Canada! 🇨🇦 pic.twitter.com/bCVlAEQpge — Concacaf Nations League (@CNationsLeague) November 18, 2023

45 mins: Jamaica 0-0 Canada

End-to-end fare. Ethan Pinnock stops Jonathan David from getting a shot away inside the penalty area, and Andre Blake then punches Alphonso Davies' cross clear
from a crowded box.

At the other end, Sam Adekugbe shows strength and speed to stop Trivante Stewart from racing clear onto a long ball.

44 mins: Jamaica 0-0 Canada

Bobby De Cordova-Reid almost set up an opener for Leon Bailey five minutes ago. This time he takes aim himself from a long way out, zipping a shot into Milan
Borjan's arms.

41 mins: Jamaica 0-0 Canada

Milan Borjan is down for an extended period of treatment.
</item 97>

<item 98>
Canada vs Jamaica live score, updates, highlights, result from CONCACAF Nations League quarterfinal second leg (Sporting News, 2023-11-21T22:35:30+00:00)
Keeps Jamaica in touch in the tie. Buchanan played an enticing ball across the six-yard box, Lowe made a good connection with the slide at the back post but
Blake got his body in the way. Impressive block.

7 mins: Canada 0-0 Jamaica, 2-1 aggregate

Johnson sends in a deep free kick for Jamaica but it's cleared for a corner. The first of the match. Johnson takes the corner but it's poorly delivered and
Canada eventually clear.

4 mins: Canada 0-0 Jamaica, 2-1 aggregate

The home side has started confidently on the ball. It's going to be a tough task for Jamaica. They have never beaten Canada on the road.

Kickoff: Canada 0-0 Jamaica, 2-1 aggregate

We are off and running at BMO Field, Toronto. It's a cold, wet, windy night here.
</item 98>

<item 99>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
Reaction from Steven Vitoria:



"It feels great to get our first win here in 35 years. It wasn't easy, far from it. Still a lot to be done but we're one step closer to where we want to
go."#CANMNT pic.twitter.com/3YYwSNCgFm — Canada Soccer (@CanadaSoccerEN) November 18, 2023

Lille striker David had two promising early opportunities, poking a shot into Milan Borjan's arms under pressure from two markers and applying a looping header
to an Alphonso Davies cross, forcing the goalkeeper to backpedal and claim.

Even if they are knocked out on Wednesday, there will be another chance for the losers of the tie to reach the Copa America.
</item 99>

<item 100>
USA squad for October friendlies 2023: USMNT roster for friendly matches vs Germany, Ghana (Sporting News, 2023-10-04T22:42:00+00:00)
Gregg Berhalter and the U.S. men's national team continue their preparations for the 2024 Copa America and 2026 FIFA World Cup with friendlies against Germany
and Ghana this month.

First, the U.S. will take on Germany in Hartford, Connecticut on October 14. The 15th-ranked Germans are under new management, so the USMNT will serve as the
debut match for new head coach Julian Nagelsmann, the 36-year-old who has been out of a job since departing Bayern Munich back in March.

Most European countries are busy with Euro 2024 qualifying, but the Germans are hosting the tournament and therefore qualify automatically, opening up their
schedule for this friendly match.

Then, on October 17, the U.S. will travel to GEODIS Park in Nashville, Tennessee for a friendly against Ghana. The two nations have a deep history of
contentious matchups, including in three consecutive World Cup tournaments in 2006, 2010, and 2014.
</item 100>
=== END ITEM id=98278bc5e4ff5cb5 ===
