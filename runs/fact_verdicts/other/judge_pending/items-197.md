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

This file has 3 items.

=== ITEM id=239286dcc650af88 ===
Gold sentences and facts:
Sentence 0: John James McCoy is a fictional character in the television drama Law & Order . He was created by Michael S. Chernuchin and portrayed by Sam Waterston from 1994 until the end of the series in 2010 . He is the second - longest tenured character on the show ( 16 seasons ) , after Lt. Anita Van Buren ( 17 seasons ; portrayed by S. Epatha Merkerson ) . He appeared in 368 episodes of Law & Order , four episodes of Law & Order : Special Victims Unit , two episodes of Law & Order : Trial by Jury , two episodes of Homicide : Life on the Street , and the made - for - TV movie Exiled .
  Fact 0.0: John James McCoy is a fictional character in the television drama Law & Order.
  Fact 0.1: John James McCoy was created by Michael S. Chernuchin.
  Fact 0.2: John James McCoy was portrayed by Sam Waterston from 1994 until the end of the series in 2010.
  Fact 0.3: John James McCoy is the second-longest tenured character on the show, with 16 seasons.
  Fact 0.4: John James McCoy's tenure ranks just after Lt. Anita Van Buren, who had 17 seasons.
  Fact 0.5: Lt. Anita Van Buren was portrayed by S. Epatha Merkerson.
  Fact 0.6: John James McCoy appeared in 368 episodes of Law & Order.
  Fact 0.7: John James McCoy appeared in four episodes of Law & Order: Special Victims Unit.
  Fact 0.8: John James McCoy appeared in two episodes of Law & Order: Trial by Jury.
  Fact 0.9: John James McCoy appeared in two episodes of Homicide: Life on the Street.
  Fact 0.10: John James McCoy appeared in the made-for-TV movie Exiled.
Sentence 1: Jack McCoy brings 24 years of experience with him as he is appointed executive assistant district attorney by Adam Schiff ( Steven Hill ) in the season - five premiere episode `` Second Opinion '' . He quickly establishes himself as a more unconventional , ruthless litigator than his predecessor , Ben Stone ( Michael Moriarty ) . He often bends -- and sometimes breaks -- trial rules to get convictions , finds tenuous rationales for charging defendants with crimes when the original charges fail to stick , and charges innocent people to frighten them into testifying against others . McCoy is found in contempt of court 80 times for such behavior , and his tactics occasionally incur negative publicity for the DA 's office . His underlying motivation , however , is not , he maintains , corruption , but a sincere desire to see justice done . To that end , McCoy has gone after defendants accused of perverting the justice system to arrange wrongful convictions with just as much determination as his more mundane cases . Such aggressive actions in the courts have earned him the nickname `` Hang ' em High McCoy '' . He has subsequently developed a reputation with both colleagues and rival attorneys , once being referred to as `` the top of the legal food chain '' by a rival attorney during a trial .
  Fact 1.0: Jack McCoy brings 24 years of experience with him.
  Fact 1.1: Jack McCoy is appointed executive assistant district attorney by Adam Schiff.
  Fact 1.2: Adam Schiff is played by Steven Hill.
  Fact 1.3: Jack McCoy is appointed in the season-five premiere episode 'Second Opinion'.
  Fact 1.4: Jack McCoy quickly establishes himself as a more unconventional, ruthless litigator than his predecessor.
  Fact 1.5: Jack McCoy's predecessor is Ben Stone.
  Fact 1.6: Ben Stone is played by Michael Moriarty.
  Fact 1.7: Jack McCoy often bends trial rules to get convictions.
  Fact 1.8: Jack McCoy sometimes breaks trial rules to get convictions.
  Fact 1.9: Jack McCoy finds tenuous rationales for charging defendants with crimes when the original charges fail to stick.
  Fact 1.10: Jack McCoy charges innocent people to frighten them into testifying against others.
  Fact 1.11: Jack McCoy is found in contempt of court 80 times for such behavior.
  Fact 1.12: Jack McCoy's tactics occasionally incur negative publicity for the DA's office.
  Fact 1.13: Jack McCoy's underlying motivation is not corruption, he maintains.
  Fact 1.14: Jack McCoy's underlying motivation is a sincere desire to see justice done.
  Fact 1.15: Jack McCoy has gone after defendants accused of perverting the justice system to arrange wrongful convictions.
  Fact 1.16: Jack McCoy pursues those defendants with just as much determination as his more mundane cases.
  Fact 1.17: Jack McCoy's aggressive actions in the courts have earned him the nickname 'Hang 'em High McCoy'.
  Fact 1.18: Jack McCoy has developed a reputation with both colleagues and rival attorneys.
  Fact 1.19: Jack McCoy was once referred to as 'the top of the legal food chain' by a rival attorney during a trial.
Sentence 2: `` Entitled '' ( onscreen ) : McCoy makes his first appearance on the series . McCoy , working with his assistant , Abbie Carmichael ( Angie Harmon ) , assists the Special Victims Unit in solving a cold case , that Briscoe handled years ago with his former partner , Detective Mike Logan ( Chris Noth ) .
  Fact 2.0: The episode 'Entitled' (onscreen) is where McCoy makes his first appearance on the series.
  Fact 2.1: McCoy works with his assistant, Abbie Carmichael.
  Fact 2.2: Abbie Carmichael is played by Angie Harmon.
  Fact 2.3: McCoy assists the Special Victims Unit in solving a cold case.
  Fact 2.4: Briscoe handled the cold case years ago.
  Fact 2.5: Briscoe handled the cold case with his former partner, Detective Mike Logan.
  Fact 2.6: Detective Mike Logan is played by Chris Noth.

Retrieved items:
<item 1>
Jack McCoy
1 Season one 4.1. 2 Season two 4.2 As district attorney 4.2. 1 Season 9 4.2. 2 Season 10 4.2. 3 Season 11 4.2. 4 Season 12 4.2. 5 Season 13 4.2. 6 Season 19 5
Reception 6 District attorney 's office timeline 7 Appearances on other TV shows 8 References Character overview ( edit ) Jack McCoy brings 24 years of
experience with him as he is appointed executive assistant district attorney by Adam Schiff ( Steven Hill ) in the season - five premiere episode `` Second
Opinion '' . He quickly establishes himself as a more unconventional , ruthless litigator than his predecessor , Ben Stone ( Michael Moriarty ) . He often bends
-- and sometimes breaks -- trial rules to get convictions , finds tenuous rationales for charging defendants with crimes when the original charges fail to stick
, and charges innocent people to frighten them into testifying against others . McCoy is found in contempt of court 80 times for such behavior , and his tactics
occasionally incur negative publicity for the DA 's office .
</item 1>

<item 2>
Jack McCoy
Jack McCoy - wikipedia Jack McCoy Jump to : navigation , search For the politician and labor activist , see Jack E. McCoy . Jack McCoy Law & Order character
First appearance `` Second Opinion '' `` Entitled '' ( SVU ) Last appearance `` Rubber Room '' ( Law & Order ) `` The Undiscovered Country '' ( SVU ) Portrayed
by Sam Waterston Time on show 1994 -- 2010 , 2018 Seasons 5 , 6 , 7 , 8 , 9 , 10 , 11 , 12 , 13 , 14 , 15 , 16 , 17 , 18 , 19 , 20 Credited appearances 368
episodes ( L&O ) 2 episodes ( HLOTS ) 4 episodes ( SVU ) 2 episodes ( TBJ ) 376 episodes ( total ) Preceded by Ben Stone ( EADA ) Arthur Branch ( DA ) ( L&O )
Succeeded by Michael Cutter ( EADA ) Information Family Rebecca McCoy ( daughter ) John James McCoy is a fictional character in the television drama Law & Order
.
</item 2>

<item 3>
Jack McCoy
D . Emil Skoda , M.D. Elizabeth Rodgers , M.D. Danielle Melnick Seasons 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 Notable episodes `` Prescription for Death ''
`` Everybody 's Favorite Bagman '' `` Manhood '' `` Aftershock '' `` Empire '' `` Mother 's Day '' `` Sunday in the Park with Jorge '' `` Public Service
Homicide '' `` Burn Card '' `` The Drowned and the Saved '' `` Dignity '' `` Fed '' `` Blackmail '' `` Steel - Eyed Death '' `` Boy on Fire '' `` Rubber Room ''
TV film Exiled : A Law & Order Movie See also Episodes Cast Law & Order franchise Retrieved from `` https://en.wikipedia.org/w/index.
</item 3>

<item 4>
Jack McCoy
`` Smoked '' ( mention ) : After an FBI special agent initially refuses to let his `` personal bag man '' co-operate with the Special Victims Unit detectives ,
ADA Sherri West ( Francie Swift ) pressures him to agree , by threatening to call McCoy and have him speak to the agent 's boss . Season 13 ( edit ) `` Scorched
Earth '' ( implied ) : McCoy is out of office by the season - 13 premiere as Cutter , by this time the new Special Victims Unit Bureau Chief ADA , comments to
Cabot that `` the new DA wants the charges dropped '' in the case they were trying at the time . Season 19 ( edit ) `` The Undiscovered Country '' ( onscreen )
: McCoy is back in office as DA . When ADA Barba 's interference in a case results in a mercy killing , leading to the entire DA 's office being in jeopardy ,
McCoy sends Barba to trial for murder . Barba is found not guilty but quits his job as an ADA and is replaced by Chicago Assistant State Attorney ( ASA ) Peter
Stone -- who has recently lost his father Benjamin Stone , the former New York Executive ADA who was replaced by McCoy himself in 1994 .
</item 4>

<item 5>
Jack McCoy
( hide ) Law & Order Characters Police Sgt . Max Greevey Sgt . Phil Cerreta Lennie Briscoe Joe Fontana Ed Green Cyrus Lupo Mike Logan Rey Curtis Nick Falco Nina
Cassady Kevin Bernard Captain Donald Cragen Lieutenant Anita Van Buren District attorneys Benjamin Stone Jack McCoy Michael Cutter Paul Robinette Claire Kincaid
Jamie Ross Abbie Carmichael Serena Southerlyn Alexandra Borgia Connie Rubirosa Adam Schiff Nora Lewin Arthur Branch Recurring characters Elizabeth Olivet , Ph.
D . Emil Skoda , M.D. Elizabeth Rodgers , M.D.
</item 5>

<item 6>
Jack McCoy
Episode 8 . November 29 , 1995 . NBC . Jump up ^ `` Thrill '' . Law & Order . Season 8 . Episode 1 . September 24 , 1997 . NBC . Jump up ^ `` Under God '' . Law
& Order . Season 13 . Episode 12 . February 5 , 2003 . NBC . Jump up ^ `` Listing for `` Confidential '' `` . The Futon Critic ( Press release ) . NBC Universal
. February 19 , 2010 . ^ Jump up to : Tucker , Ken . `` TV : Sam Waterston 's bark keeps giving Law & Order its bite '' , Entertainment Weekly 1026 ( December
19 , 2008 ) : 49 . ( hide ) Law & Order Characters Police Sgt . Max Greevey Sgt .
</item 6>

<item 7>
Jack McCoy
As Kopell repeatedly stymies McCoy 's prosecutorial efforts , McCoy takes the position that Kopell is not acting as an independent attorney , but as a
participant in organized crime , and eventually prosecutes Kopell for conspiracy in the juror 's murder . He tells Kopell 's wife that the prosecution is not
personal , but she angrily replies that McCoy simply wants the final victory over a rival . By the end of the episode , though he has won the case , McCoy is so
troubled that he does not even want to share an elevator with Kincaid . While McCoy was not exactly a part of the 1960s counterculture , he did protest against
the policies of the Richard Nixon administration , particularly the Vietnam War . In 1972 , he published an article in the New York University Law Review in
defense of Catholic priests who had been opposed to the conflict . He does retain some of the wild streak from his youth ; he is a fan of The Clash and he rides
a Yamaha motorcycle . He is opposed to the Iraq War .
</item 7>

<item 8>
Jack McCoy
Although McCoy insists that he is a prosecutor , and not a politician , McCoy replaces Branch as the DA immediately thereafter . In Law & Order : Special
Victims Unit ( edit ) McCoy has appeared in four episodes of Law & Order : Special Victims Unit ; however , he is often referred to in the series , and his
actions affect the ADAs working with the Special Victims Unit . As executive assistant district attorney ( edit ) Season one ( edit ) `` Entitled '' ( onscreen
) : McCoy makes his first appearance on the series . McCoy , working with his assistant , Abbie Carmichael ( Angie Harmon ) , assists the Special Victims Unit
in solving a cold case , that Briscoe handled years ago with his former partner , Detective Mike Logan ( Chris Noth ) . Season two ( edit ) `` Baby Killer '' (
mention ) : After a murder intertwines with ADA Alexandra Cabot 's ( Stephanie March ) sex - crimes case , Chief Assistant District Attorney Charlie Phillips (
Jeffrey DeMunn ) , Lewin 's second in command , hands the murder case to McCoy . As district attorney ( edit ) Season 9 ( edit ) `` Blinded '' ( onscreen ) :
McCoy had been promoted to district attorney .
</item 8>

<item 9>
Jack McCoy
wikipedia.org/w/index.php?title=Jack_McCoy&oldid=838021970 '' Categories : Law & Order characters Fictional lawyers Fictional American people of Irish descent
Fictional characters introduced in 1994 Fictional district attorneys Fictional victims of child abuse Crossover characters in television Hidden categories :
Pages using deprecated image syntax Articles using Infobox character with multiple unlabeled fields Talk Contents About Wikipedia Deutsch Hrvatski 日本 語
Português Srpskohrvatski / српскохрватски Edit links This page was last edited on 24 April 2018 , at 13 : 14 . About Wikipedia
</item 9>

<item 10>
Jack McCoy
NBC . Jump up ^ `` Access Nation '' . Law & Order . Season 12 . Episode 15 . February 27 , 2002 . NBC . Jump up ^ `` Rebels '' . Law & Order . Season 6 .
Episode 2 . September 27 , 1995 . NBC . Jump up ^ `` Embedded '' . Law & Order . Season 14 . Episode 8 . November 19 , 2003 . NBC . Jump up ^ `` Burned '' . Law
& Order . Season 8 . Episode 9 . December 10 , 1997 . NBC . Jump up ^ `` Deadbeat '' . Law & Order . Season 7 . Episode 7 . November 13 , 1996 . NBC . Jump up ^
`` Good Faith '' . Law & Order . Season 17 . Episode 17 . March 30 , 2007 . NBC . Jump up ^ `` Angel '' . Law & Order . Season 6 . Episode 8 . November 29 ,
1995 . NBC .
</item 10>

<item 11>
Jack McCoy
It 's You '' Season 7 Episode 15 : `` Sideshow '' Law & Order : Special Victims Unit Season 1 Episode 15 : `` Entitled '' Season 9 Episode 7 : `` Blinded ''
Season 11 Episode 21 : `` Torch '' Season 19 Episode 13 : `` The Undiscovered Country '' Law & Order : Trial by Jury Episode 1 : `` The Abominable Showman ''
Episode 8 : `` Skeleton '' References ( edit ) Jump up ^ ( 1 ) . New York Landmarks Conservancy . ^ Jump up to : `` Trophy '' . Law & Order . Season 6 . Episode
12 . January 31 , 1996 . NBC . Jump up ^ `` Chosen '' . Law & Order . Season 13 . Episode 11 . January 15 , 2003 . NBC . Jump up ^ `` The Drowned and the Saved
'' . Law & Order . Season 19 . Episode 22 . June 3 , 2009 . NBC . ^ Jump up to : `` Aftershock '' . Law & Order . Season 6 .
</item 11>

<item 12>
Jack McCoy
By the end of the 18th season , however , McCoy discovers that Shalvoy is involved in a prostitution scandal that is tied to a murder case he is prosecuting .
Angered and disappointed , McCoy orders Cutter to start investigating Shalvoy , who retaliates by lending his support to McCoy 's opponent in the election . In
the last episode of season 19 , `` The Drowned and the Saved '' , Cutter uncovers evidence that Shalvoy tried to buy a Senate seat for his wife , and threatens
him with public disgrace unless he resigns . McCoy 's opponent suddenly has no patron , giving McCoy good prospects for victory . In the opening episode of
season 20 , McCoy was revealed to have won the election ; he serves as DA for the remainder of this final season of Law & Order . Personal Life ( edit ) While
he is a brilliant legal mind , McCoy has more than a few personal demons . He was abused by his father , an Irish Chicago policeman who had also beat Jack 's
mother , and who eventually died of cancer . McCoy says that his determination and unyielding work ethic are a byproduct of having been harshly punished by his
father for losing at anything .
</item 12>

<item 13>
Jack McCoy
He was created by Michael S. Chernuchin and portrayed by Sam Waterston from 1994 until the end of the series in 2010 . He is the second - longest tenured
character on the show ( 16 seasons ) , after Lt. Anita Van Buren ( 17 seasons ; portrayed by S. Epatha Merkerson ) . He appeared in 368 episodes of Law & Order
, four episodes of Law & Order : Special Victims Unit , two episodes of Law & Order : Trial by Jury , two episodes of Homicide : Life on the Street , and the
made - for - TV movie Exiled . Waterston 's performance as McCoy on the New York - based series was so popular that it resulted in him being declared a ``
Living Landmark '' by the New York Landmarks Conservancy , along with fellow longtime series cast member Jerry Orbach ( who portrayed the popular police
detective Lennie Briscoe for 12 years ) . Contents ( hide ) 1 Character overview 2 Personal life 3 Notable conflicts 4 In Law & Order : Special Victims Unit 4.1
As executive assistant district attorney 4.1.
</item 13>

<item 14>
Jack McCoy
District attorney 's office timeline ( edit ) Time period Executive assistant district attorney ( EADA ) Assistant district attorney ( ADA ) District attorney (
DA ) 1994 -- 1996 Jack McCoy Claire Kincaid Adam Schiff 1996 -- 1998 Jamie Ross 1998 -- 2000 Abbie Carmichael 2000 -- 2001 Nora Lewin 2001 -- 2002 Serena
Southerlyn 2002 -- 2005 Arthur Branch 2005 -- 2006 Alexandra Borgia 2006 -- 2007 Connie Rubirosa 2008 -- 2010 Michael Cutter Jack McCoy Appearances on other TV
shows ( edit ) Homicide : Life on the Street Season 6 Episode 5 : `` Baby ,
</item 14>

<item 15>
Jack McCoy
Reception ( edit ) Entertainment Weekly television critic Ken Tucker has praised Law & Order 's creator Dick Wolf for putting McCoy at the center of `` some of
the best episodes of the immortal series ' 19th season . '' Tucker elaborates how the character , riding `` herd over a couple of stubborn young bucks --
assistant DAs Mike Cutter ( Linus Roache ) and Connie Rubirosa ( Alana de la Garza ) -- McCoy argues , bellows orders , and croaks with outrage when his charges
disobey his legal advice . ''
</item 15>

<item 16>
Jack McCoy
This occasionally presents political difficulties for the new district attorney . More than once , McCoy berates Cutter for reckless conduct , in the same
manner as he was berated by district attorneys when he was executive assistant district attorney . In the season - 19 episode `` Lucky Stiff '' , McCoy begins
his election campaign for New York County District Attorney after serving the last season and a half as interim DA . In the season - 19 episode `` Promote This
'' , in 1991 his wife Ellen ( whom he was divorcing ) is revealed to have unknowingly employed an undocumented immigrant as a nanny . This causes McCoy
political havoc during a murder case where the motive was racism against illegal immigrants of Hispanic descent . In the episode `` Skate or Die '' , the place
where his final campaign fundraiser would be held is discovered by the organizers to be owned by a man who served a 20 - year prison sentence for racketeering .
Eventually , the final campaign fundraiser is held at a Chinese seafood restaurant with a kosher section . McCoy was hand - picked for the interim DA position
by Governor Donald Shalvoy ( Tom Everett Scott ) , and the two initially have a friendly , productive working relationship .
</item 16>

<item 17>
Jack McCoy
McCoy was initially supposed to appear in the episode . `` Witness '' ( mention ) : Cabot 's material witness in a crime is arrested by the Immigration and
Customs Enforcement and is taken to a detention facility in New Jersey due to known terrorist links . The witness is released from the facility after McCoy
calls the U.S. Attorney to have her released . `` Torch '' ( onscreen ) : McCoy transfers ADA Jo Marlowe ( Sharon Stone ) to SVU . He enlists her to take up a
case of two young girls who were killed in a suspicious fire , because `` when the DA ( McCoy ) sees dead little kids , he thinks special victims . '' McCoy
makes his third appearance on SVU , in the squad room , where he pressures Marlowe to take the case to trial . McCoy is brought up again at the end of the
episode when Marlowe mentions she needs to give him the bill for the house used in the fire recreation . Season 12 ( edit ) `` Wet '' ( mention ) : ADA Mikka
Von ( Paula Patton ) is assigned to the Special Victims Unit , as their new permanent ADA .
</item 17>

<item 18>
Jack McCoy
The following episode explains that he is exonerated by the ethics committee . In `` DWB '' ( season 9 ) , McCoy , in contradiction of Schiff 's direct order ,
sues to invalidate a federal plea bargain to force a suspect to deal with the New York DA 's office . McCoy assures Schiff that the federal judgment will
eventually be overturned on appeal ; Schiff retorts that , if it is not , `` your letter of resignation will be on my desk '' . In `` Refuge , part II '' (
season 9 ) , McCoy again disobeys a direct order from Schiff by instructing the police to imprison suspected Russian mobsters without charge . Near the end of
the episode , a suggestion is made that McCoy is ready to resign over this issue , but Schiff simply says , `` No martyrs '' and allows him to remain in his job
. In `` Invaders '' ( season 16 ) , after the brutal murder of ADA Alexandra Borgia ( Annie Parisse ) , McCoy pushes the envelope even further when he arranges
to present a sham prosecution to intimidate a corrupt Drug Enforcement Administration agent to turn state 's evidence against Borgia 's murderers .
</item 18>

<item 19>
Jack McCoy
His underlying motivation , however , is not , he maintains , corruption , but a sincere desire to see justice done . To that end , McCoy has gone after
defendants accused of perverting the justice system to arrange wrongful convictions with just as much determination as his more mundane cases . Such aggressive
actions in the courts have earned him the nickname `` Hang ' em High McCoy '' . He has subsequently developed a reputation with both colleagues and rival
attorneys , once being referred to as `` the top of the legal food chain '' by a rival attorney during a trial . Following the 17th season ( 2006 -- 2007 ) ,
Jack McCoy was appointed interim district attorney , taking over from Arthur Branch ( Fred Thompson ) . McCoy 's appearance on Law & Order : Special Victims
Unit on the November 13 , 2007 , episode `` Blinded '' , marked his first appearance in the Law & Order universe as district attorney . The replacement for his
former position is Michael Cutter ( Linus Roache ) , a prosecutor with a penchant for recklessness not unlike McCoy 's own in his younger days . This
occasionally presents political difficulties for the new district attorney .
</item 19>

<item 20>
Jack McCoy
When that trick fails , McCoy , hoping the agent would lead police to the killers , orders him released . While the murderers are arrested and the corrupt agent
is killed , the severely unorthodox strategies used in the case lead to McCoy being removed from the case by order of the governor of New York . He is replaced
for the duration of the case with an attorney from the New York State Attorney General 's office . In `` The Family Hour '' ( season 17 ) , in which a state
senator is on trial for murder , medical examiner Elizabeth Rodgers ( Leslie Hendrix ) cites the wrong book during cross examination and later confesses to
McCoy about it . McCoy wishes to disclose the error to the judge , but DA Arthur Branch ( Thompson ) decides the error is not exculpatory , and he orders McCoy
to keep quiet . When McCoy refuses to cooperate , ADA Connie Rubirosa ( Alana de la Garza ) gives the trial 's closing summation instead of him . Although
Rubirosa wins the case , McCoy submits his letter of resignation in protest . Branch appears to dissuade him from resigning and says he would not be `` in this
chair forever . ''
</item 20>
=== END ITEM id=239286dcc650af88 ===

=== ITEM id=60564247830dbd32 ===
Gold sentences and facts:
Sentence 0: The Dead Sea ( Hebrew : יָם הַמֶּלַח ‬ Yam ha - Melah lit . Sea of Salt ; Arabic : البحر الميت ‎ Al - Bahr al - Mayyit ) is a salt lake bordered by Jordan to the east and Israel and Palestine to the west . Its surface and shores are 430.5 metres ( 1,412 ft ) below sea level , Earth 's lowest elevation on land . The Dead Sea is 304 m ( 997 ft ) deep , the deepest hypersaline lake in the world . With a salinity of 342 g / kg , or 34.2 % , ( in 2011 ) , it is 9.6 times as salty as the ocean and one of the world 's saltiest bodies of water . This salinity makes for a harsh environment in which plants and animals can not flourish , hence its name . The Dead Sea is 50 kilometres ( 31 mi ) long and 15 kilometres ( 9 mi ) wide at its widest point . It lies in the Jordan Rift Valley , and its main tributary is the Jordan River .
  Fact 0.0: The Dead Sea is also called יָם הַמֶּלַח (Yam ha-Melah) in Hebrew, which means Sea of Salt.
  Fact 0.1: The Dead Sea is also called البحر الميت (Al-Bahr al-Mayyit) in Arabic.
  Fact 0.2: The Dead Sea is a salt lake.
  Fact 0.3: The Dead Sea is bordered by Jordan to the east.
  Fact 0.4: The Dead Sea is bordered by Israel and Palestine to the west.
  Fact 0.5: The surface and shores of the Dead Sea are 430.5 metres (1,412 ft) below sea level.
  Fact 0.6: The surface and shores of the Dead Sea are Earth's lowest elevation on land.
  Fact 0.7: The Dead Sea is 304 m (997 ft) deep.
  Fact 0.8: The Dead Sea is the deepest hypersaline lake in the world.
  Fact 0.9: In 2011, the Dead Sea had a salinity of 342 g/kg, or 34.2%.
  Fact 0.10: The Dead Sea is 9.6 times as salty as the ocean.
  Fact 0.11: The Dead Sea is one of the world's saltiest bodies of water.
  Fact 0.12: The Dead Sea's salinity makes for a harsh environment in which plants and animals cannot flourish.
  Fact 0.13: The Dead Sea's name comes from its harsh environment in which plants and animals cannot flourish.
  Fact 0.14: The Dead Sea is 50 kilometres (31 mi) long.
  Fact 0.15: The Dead Sea is 15 kilometres (9 mi) wide at its widest point.
  Fact 0.16: The Dead Sea lies in the Jordan Rift Valley.
  Fact 0.17: The main tributary of the Dead Sea is the Jordan River.

Retrieved items:
<item 1>
Dead Sea
Dead Sea - wikipedia Dead Sea Jump to : navigation , search For the novel , see Dead Sea ( novel ) . Dead Sea ים המלח ‬ ( in Hebrew ) البحر الميت ( in Arabic )
A view of the sea from the Israeli shore Location Israel Jordan Palestine Coordinates 31 ° 30 ′ N 35 ° 30 ′ E ﻿ / ﻿ 31.500 ° N 35.500 ° E ﻿ / 31.500 ; 35.500
Coordinates : 31 ° 30 ′ N 35 ° 30 ′ E ﻿ / ﻿ 31.500 ° N 35.500 ° E ﻿ / 31.500 ; 35.500 Lake type Endorheic Hypersaline Primary inflows Jordan River Primary
outflows None Catchment area 41,650 km ( 16,080 sq mi ) Basin countries Israel Jordan Palestine Max. length 50 km ( 31 mi ) ( northern basin only ) Max . width
15 km ( 9.3 mi ) Surface area 605 km ( 234 sq mi ) ( 2016 ) Average depth 199 m ( 653 ft ) Max .
</item 1>

<item 2>
Dead Sea
depth 298 m ( 978 ft ) ( elevation of deepest point , 728 m BSL ( below sea level ) , minus current surface elevation ) Water volume 114 km ( 27 cu mi ) Shore
length 135 km ( 84 mi ) Surface elevation − 430.5 m ( − 1,412 ft ) ( 2016 ) References Shore length is not a well - defined measure . Play media Short video
about the Dead Sea from the Israeli News Company The Dead Sea ( Hebrew : יָם הַמֶּלַח ‬ Yam ha - Melah lit . Sea of Salt ; Arabic : البحر الميت ‎ Al - Bahr al -
Mayyit ) is a salt lake bordered by Jordan to the east and Israel and Palestine to the west . Its surface and shores are 430.5 metres ( 1,412 ft ) below sea
level , Earth 's lowest elevation on land . The Dead Sea is 304 m ( 997 ft ) deep , the deepest hypersaline lake in the world .
</item 2>

<item 3>
Dead Sea
Along the southwestern side of the lake is a 210 m ( 700 ft ) tall halite formation called `` Mount Sodom '' . Natural History There are two contending
hypotheses about the origin of the low elevation of the Dead Sea . The older hypothesis is that the Dead Sea lies in a true rift zone , an extension of the Red
Sea Rift , or even of the Great Rift Valley of eastern Africa . A more recent hypothesis is that the Dead Sea basin is a consequence of a `` step - over ''
discontinuity along the Dead Sea Transform , creating an extension of the crust with consequent subsidence . Around 3.7 million years ago , what is now the
valley of the Jordan River , Dead Sea , and the northern Wadi Arabah was repeatedly inundated by waters from the Mediterranean Sea . The waters formed in a
narrow , crooked bay that is called by geologists the Sedom Lagoon , which was connected to the sea through what is now the Jezreel Valley . The floods of the
valley came and went depending on long - scale climate change . The Sedom Lagoon deposited beds of salt that eventually became 2.5 km ( 1.55 mi ) thick .
</item 3>

<item 4>
Dead Sea
Dunaliella in turn nourished carotenoid - containing ( red - pigmented ) halobacteria , whose presence caused the color change . Since 1980 , the Dead Sea basin
has been dry and the algae and the bacteria have not returned in measurable numbers . In 2011 a group of scientists from Be'er Sheva , Israel and Germany
discovered fissures in the floor of the Dead Sea by scuba diving and observing the surface . These fissures allow fresh and brackish water to enter the Dead Sea
. They sampled biofilms surrounding the fissures and discovered numerous species of bacteria and archaea . Many animal species live in the mountains surrounding
the Dead Sea . Hikers can see ibex , hares , hyraxes , jackals , foxes , and even leopards . Hundreds of bird species inhabit the zone as well . Both Jordan and
Israel have established nature reserves around the Dead Sea . The delta of the Jordan River was formerly a jungle of papyrus and palm trees . The Jewish
historian Flavius Josephus described Jericho as `` the most fertile spot in Judea '' .
</item 4>

<item 5>
Dead Sea
Around 10,000 years ago , the lake 's level dropped dramatically , probably to even lower than today 's . During the last several thousand years , the lake has
fluctuated approximately 400 m ( 1,300 ft ) , with some significant drops and rises . Current theories as to the cause of this dramatic drop in levels rule out
volcanic activity ; therefore , it may have been a seismic event . Climate The Dead Sea 's climate offers year - round sunny skies and dry air . It has less
than 50 millimetres ( 2 in ) mean annual rainfall and a summer average temperature between 32 and 39 ° C ( 90 and 102 ° F ) . Winter average temperatures range
between 20 and 23 ° C ( 68 and 73 ° F ) . The region has weaker ultraviolet radiation , particularly the UVB ( erythrogenic rays ) . Given the higher
atmospheric pressure , the air has a slightly higher oxygen content ( 3.3 % in summer to 4.8 % in winter ) as compared to oxygen concentration at sea level .
</item 5>

<item 6>
Dead Sea
The remoteness of the region attracted Greek Orthodox monks since the Byzantine era . Their monasteries , such as Saint George in Wadi Kelt and Mar Saba in the
Judaean Desert , are places of pilgrimage . Modern times In the 19th century the River Jordan and the Dead Sea were explored by boat primarily by Christopher
Costigan in 1835 , Thomas Howard Molyneux in 1847 , William Francis Lynch in 1848 , and John MacGregor in 1869 . The full text of W.F. Lynch 's 1949 book
Narrative of the United States ' Expedition to the River Jordan and the Dead Sea is available online . Charles Leonard Irby and James Mangles travelled along
the shores of the Dead Sea already in 1817 - 18 , but did n't navigate on its waters . World 's lowest ( dry ) point , Jordan , 1971 Explorers and scientists
arrived in the area to analyze the minerals and research the unique climate .
</item 6>

<item 7>
Dead Sea
There are no outlet streams . The Mujib River , biblical Arnon , is one the larger water sources of the Dead Sea other than the Jordan . The Wadi Mujib valley ,
420 m below the sea level in the southern of Jordan valley , is a biosphere reserve , with an area of 212 km ( 82 sq mi ) . Other more substantial sources are
Wadi Darajeh ( Arabic ) / Nahal Dragot ( Hebrew ) , and Nahal Arugot . Wadi Hasa ( biblical Zered ) is another wadi flowing into the Dead Sea . Rainfall is
scarcely 100 mm ( 4 in ) per year in the northern part of the Dead Sea and barely 50 mm ( 2 in ) in the southern part . The Dead Sea zone 's aridity is due to
the rainshadow effect of the Judaean Mountains . The highlands east of the Dead Sea receive more rainfall than the Dead Sea itself . To the west of the Dead Sea
, the Judaean mountains rise less steeply and are much lower than the mountains to the east .
</item 7>

<item 8>
Dead Sea
Yehouda Enzel , et al. , eds ( 2006 ) New Frontiers in Dead Sea Paleoenvironmental Research , Geological Society of America , ISBN 0 - 8137 - 2401 - 5 Niemi ,
Tina M. , Ben - Avraham , Z. , and Gat , J. , eds. , 1997 , The Dead Sea : The Lake and Its Setting : N.Y. , Oxford University Press , 286 p . World Bank ,
Poverty Reduction and Economic Management Department , Area C and the Future of the Palestinian Economy , October 2 , 2013 External links Media related to Dead
Sea at Wikimedia Commons Dead Sea travel guide from Wikivoyage ( Israeli and West Bank part and Jordanian part ) The dictionary definition of Dead Sea at
Wiktionary Earth 's oceans and seas Arctic Ocean Amundsen Gulf Barents Sea Beaufort Sea Chukchi Sea East Siberian Sea Greenland Sea Gulf of Boothia Kara Sea
Laptev Sea Lincoln Sea Prince Gustav Adolf Sea Pechora Sea Queen Victoria Sea Wandel Sea White Sea Atlantic Ocean Adriatic Sea Aegean Sea Alboran Sea
Archipelago Sea Argentine Sea Baffin Bay
</item 8>

<item 9>
Dead Sea
Highway 65 runs north - south on the Jordanian side from near Jordan 's northern tip down past the Dead Sea to the port of Aqaba . Human History Mount Sodom ,
Israel , showing the so - called `` Lot 's Wife '' pillar ( made of halite like the rest of the mountain ) A cargo boat on the Dead Sea as seen on the Madaba
Map , from the 6th century AD Biblical period Dwelling in caves near the Dead Sea is recorded in the Hebrew Bible as having taken place before the Israelites
came to Canaan , and extensively at the time of King David . Just northwest of the Dead Sea is Jericho . Somewhere , perhaps on the southeastern shore , would
be the cities mentioned in the Book of Genesis which were said to have been destroyed in the time of Abraham : Sodom and Gomorra ( Genesis 18 ) and the three
other `` Cities of the Plain '' , Admah , Zeboim and Zoar ( Deuteronomy 29 : 23 ) . Zoar escaped destruction when Abraham 's nephew Lot escaped to Zoar from
Sodom ( Genesis 19 : 21 - 22 ) .
</item 9>

<item 10>
Dead Sea
Jordanian Dead Sea mineral industries generate about $1.2 billion in sales ( equivalent to 4 percent of Jordan 's GDP ) . West Bank The Palestinian Dead Sea
Coast is about 40 kilometres ( 25 miles ) long . The Palestinian economy is unable to benefit from Dead Sea chemicals due to restricted access , permit issues
and the uncertainties of the investment climate . The World Bank estimates that a Palestinian Dead Sea chemicals industry could generate $918 m incremental
value added per year , `` almost equivalent to the contribution of the entire manufacturing sector of Palestinian territories today '' . Extraction Both
companies , Dead Sea Works Ltd. and Arab Potash , use extensive salt evaporation pans that have essentially diked the entire southern end of the Dead Sea for
the purpose of producing carnallite , potassium magnesium chloride , which is then processed further to produce potassium chloride . The ponds are separated by
a central dike that runs roughly north - south along the international border . The power plant on the Israeli side allows production of magnesium metal ( by a
subsidiary , Dead Sea Magnesium Ltd . ) .
</item 10>

<item 11>
Dead Sea
West Bank The Palestinian Dead Sea Coast is about 40 kilometres ( 25 miles ) long . The World Bank estimates that a Palestinian Dead Sea tourism industry could
generate $290 million of revenues per year and 2,900 jobs . However , Palestinians have been unable to obtain construction permits for tourism - related
investments on the Dead Sea . According to the World Bank , Officials in the Palestinian Ministry of Tourism and Antiquities state that the only way to apply
for such permits is through the Joint Committees established under the Oslo Agreement , but the relevant committee has not met with any degree of regularity
since 2000 . Chemical industry The southern basin of the Dead Sea as of 1817 - 18 , with the Lisan Peninsula and its ford ( now named Lynch Strait ) . North is
to the right . View of salt evaporation pans on the Dead Sea , taken in 1989 from the Space Shuttle Columbia ( STS - 28 ) . The southern half is separated from
the northern half at what used to be the Lisan Peninsula because of the fall in level of the Dead Sea . View of the mineral evaporation ponds almost 12 years
later ( STS - 102 ) .
</item 11>

<item 12>
Dead Sea
The Greeks called it Lake Asphaltites ( Attic Greek ἡ Θάλαττα ἀσφαλτῖτης , hē Thálatta asphaltĩtēs , `` the Asphaltite sea '' ) . Geography Satellite photograph
showing the location of the Dead Sea east of the Mediterranean Sea The Dead Sea is an endorheic lake located in the Jordan Rift Valley , a geographic feature
formed by the Dead Sea Transform ( DST ) . This left lateral - moving transform fault lies along the tectonic plate boundary between the African Plate and the
Arabian Plate . It runs between the East Anatolian Fault zone in Turkey and the northern end of the Red Sea Rift offshore of the southern tip of Sinai . It is
here that the Upper Jordan River / Sea of Galilee / Lower Jordan River water system comes to an end . The Jordan River is the only major water source flowing
into the Dead Sea , although there are small perennial springs under and around the Dead Sea , forming pools and quicksand pits along the edges . There are no
outlet streams .
</item 12>

<item 13>
Dead Sea
As the water level decreases , the characteristics of the Sea and surrounding region may substantially change . The Dead Sea level drop has been followed by a
groundwater level drop , causing brines that used to occupy underground layers near the shoreline to be flushed out by freshwater . This is believed to be the
cause of the recent appearance of large sinkholes along the western shore -- incoming freshwater dissolves salt layers , rapidly creating subsurface cavities
that subsequently collapse to form these sinkholes . Gully in unconsolidated Dead Sea sediments exposed by recession of water levels . It was excavated by
floods from the Judean Mountains in less than a year . In May 2009 at the World Economic Forum , Jordan announced its plans to construct the `` Jordan National
Red Sea Development Project '' ( JRSP ) . This is a plan to convey seawater from the Red Sea near Aqaba to the Dead Sea . Water would be desalinated along the
route to provide fresh water to Jordan , with the brine discharge sent to the Dead Sea for replenishment .
</item 13>

<item 14>
Dead Sea
The Jordan Times . 10 July 2016 . Retrieved 12 July 2016 . Jump up ^ `` Google Street View '' . Jump up ^ `` Wealth From The Dead Sea '' . Popular Mechanics .
Chicago : Hearst Magazines . 54 ( 5 ) : 794 -- 798 . November 1930 . Jump up ^ Hurlbert , Stuart H. ( 6 December 2012 ) . `` Saline Lakes V : Proceedings of the
Vth International Symposium on Inland Saline Lakes , held in Bolivia , 22 -- 29 March 1991 '' . Springer Science & Business Media -- via Google Books . Jump up
^ Schechter , Asher ( 14 April 2013 ) . `` Who Really Owns the Dead Sea ? '' -- via Haaretz . Jump up ^ `` Overview of Middle East Water Resources_Dead Sea '' .
Jewish Virtual Library . December 1998 . Retrieved 31 May 2014 . Jump up ^ C. Klein ; A. Flohn . Contribution to the Knowledge in the Fluctuations of the Dead
Sea Level . 38 .
</item 14>

<item 15>
Dead Sea
. Haaretz. 7 October 2016 . Archived from the original on 22 December 2016 . ^ Jump up to : Dead Sea Data Summary 2015. Water Authority of Israel . The World
Bank - ' The Red Sea - Dead Sea Water Conveyance Study Program ' - 2013 Archived 2013 - 09 - 15 at the Wayback Machine ... ^ Jump up to : `` Long - Term changes
in the Dead Sea '' . Israel Oceanographic and Limnological Research - Israel Marine Data Center ( ISRAMAR ) . ^ Jump up to : The first article al - is
unnecessary and usually not used . Jump up ^ `` Israel and Jordan Sign ' Historic ' $900 Million Deal to Save the Dead Sea '' . Newsweek . Jump up ^ Goetz ,
P.W. , ed. ( 1986 ) . `` The New Encyclopædia Britannica ( 15th ed . ) '' . 3 . Chicago : 937 . Jump up ^ RW McColl , ed. ( 2005 ) . Encyclopedia of world
geography . Facts on File . p.
</item 15>

<item 16>
Dead Sea
Approximately two million years ago , the land between the Rift Valley and the Mediterranean Sea rose to such an extent that the ocean could no longer flood the
area . Thus , the long lagoon became a landlocked lake . The Sedom Lagoon extended at its maximum from the Sea of Galilee in the north to somewhere around 50 km
( 30 mi ) south of the current southern end of the Dead Sea , and the subsequent lakes obviously never surpassed this expanse . The Hula Depression was never
part of any of these water bodies due to its higher elevation and the high threshold of the Korazim block separating it from the Sea of Galilee basin . The
first prehistoric lake to follow the Sedom Lagoon is named Lake Amora , followed by Lake Lisan and finally by the Dead Sea . The water levels and salinity of
these lakes have either risen or fallen as an effect of the tectonic dropping of the valley bottom , and due to climate variation . As the climate became more
arid , Lake Lisan finally shrank and became saltier , leaving the Dead Sea as its last remainder .
</item 16>

<item 17>
Dead Sea
With a salinity of 342 g / kg , or 34.2 % , ( in 2011 ) , it is 9.6 times as salty as the ocean and one of the world 's saltiest bodies of water . This salinity
makes for a harsh environment in which plants and animals can not flourish , hence its name . The Dead Sea is 50 kilometres ( 31 mi ) long and 15 kilometres ( 9
mi ) wide at its widest point . It lies in the Jordan Rift Valley , and its main tributary is the Jordan River . The Dead Sea has attracted visitors from around
the Mediterranean basin for thousands of years . It was one of the world 's first health resorts ( for Herod the Great ) , and it has been the supplier of a
wide variety of products , from asphalt for Egyptian mummification to potash for fertilisers . People also use the salt and the minerals from the Dead Sea to
create cosmetics and herbal sachets . The Dead Seawater has a density of 1.24 kg / litre , which makes swimming similar to floating . The Dead Sea is receding
at an alarming rate .
</item 17>

<item 18>
Dead Sea
In January 2015 it was reported that the level of water is now dropping by 1 m ( 3 ft ) a year . On 27 November 2016 , it was announced that the Jordanian
government is shortlisting five consortiums to implement the project . Jordan 's ministry of Water and Irrigation said that the $100 million first phase of the
project will begin construction in the first quarter of 2018 , and will be completed by 2021 . Views in 1972 , 1989 , and 2011 compared See also Red Sea -- Dead
Sea Water Conveyance Aral Sea Dead Sea Works Great Salt Lake List of drying lakes List of places on land with elevations below sea level Mediterranean -- Dead
Sea Canal Benjamin Elazari Volcani World Discoveries III : Dead Sea References ^ Jump up to : `` Virtual Israel Experience : The Dead Sea '' . Jewish Virtual
Library . Retrieved 21 January 2013 . ^ Jump up to : `` The Dead Sea Is Dying Fast : Is It Too Late to Save It , or Was It Always a Lost Cause ? '' . Haaretz. 7
October 2016 .
</item 18>

<item 19>
Dead Sea
In Roman and Byzantine times , sugarcane , henna , and sycamore fig all made the lower Jordan valley wealthy . One of the most valuable products produced by
Jericho was the sap of the balsam tree , which could be made into perfume . By the 19th century , Jericho 's fertility had disappeared . Human settlement There
are several small communities near the Dead Sea . These include Ein Gedi , Neve Zohar and the Israeli settlements in the Megilot Regional Council : Kalya ,
Mitzpe Shalem and Avnat . There is a nature preserve at Ein Gedi , and several Dead Sea hotels are located on the southwest end at Ein Bokek near Neve Zohar .
Highway 90 runs north - south on the Israeli side for a total distance of 565 km ( 351 mi ) from Metula on the Lebanese border in the north to its southern
terminus at the Egyptian border near the Red Sea port of Eilat . Potash City is a small community on the Jordanian side of the Dead Sea , and others including
Suweima .
</item 19>

<item 20>
Dead Sea
Year Water level ( m ) Surface ( km ) 1930 − 390 1050 1980 − 400 680 − 407 675 − 411 670 − 417 662 − 423 655 2016 − 430.5 605 Sources : Israel Oceanographic and
Limnological Research , Haaretz , Jewish Virtual Library , Jordan Valley Authority . In October 2009 , the Jordanians announced accelerated plans to extract
around 300 million cubic metres ( 11 billion cubic feet ) of water per year from the Red Sea , desalinate it for use as fresh water and send the waste water to
the Dead Sea by tunnel , despite concerns about inadequate time to assess the potential environmental impact . According to Jordan 's minister for water ,
General Maysoun Zu'bi , this project could be considered as the first phase of the Red Sea -- Dead Sea Water Conveyance . In December 2013 , Israel , Jordan and
the Palestinian Authority signed an agreement for laying a water pipeline to link the Red Sea with the Dead Sea . The pipeline will be 180 km ( 110 mi ) long
and is estimated to take up to five years to complete .
</item 20>
=== END ITEM id=60564247830dbd32 ===

=== ITEM id=59dcddb6243eef9c ===
Gold sentences and facts:
Sentence 0:  Built in 1988 by the TOGO company, it was the fastest roller coaster in the world when it was built (taking the record from American Eagle at Six Flags Great America).
  Fact 0.0: The roller coaster was built in 1988 by the TOGO company.
  Fact 0.1: The roller coaster built by the TOGO company was the fastest roller coaster in the world when it was built.
  Fact 0.2: The roller coaster built by the TOGO company took the record for fastest roller coaster in the world from American Eagle at Six Flags Great America.
Sentence 1: TOGO (株式会社トーゴ , Kabushiki-gaisha Tōgo ) was a Japanese amusement ride company that built roller coasters, giant wheels, carousels, flumes, dark rides, sky cycles and other amusement rides.
  Fact 1.0: TOGO (株式会社トーゴ, Kabushiki-gaisha Tōgo) was a Japanese amusement ride company.
  Fact 1.1: TOGO built roller coasters.
  Fact 1.2: TOGO built giant wheels.
  Fact 1.3: TOGO built carousels.
  Fact 1.4: TOGO built flumes.
  Fact 1.5: TOGO built dark rides.
  Fact 1.6: TOGO built sky cycles.
  Fact 1.7: TOGO built other amusement rides.

Retrieved items:
<item 1>
Bombardier Inc.
Bombardier Inc. (] ) is a multinational aerospace and transportation company based in Montreal, Quebec, Canada.

 Starting as a maker of snow machines or snowmobiles, over the years it has grown into a large manufacturer of regional airliners, business jets, mass
transportation equipment, and recreational equipment, and a provider of financial services.
</item 1>

<item 2>
Castle Park (amusement park)
Castle Park, formerly Castle Amusement Park, is a 25-acre amusement park and family amusement center located in Riverside, California.

 The park utilizes a medieval "castle" theme and includes attractions such as a miniature golf course, arcade, and 27 amusement rides including three roller
coasters such as "Merlin's Revenge", a junior rollercoaster, "Screamin' Demon" a spinning Wild Mouse rollercoaster, and "Little Dipper", a children's
rollercoaster.

 The main "castle" themed building, houses the arcade as well as its only dark ride; "Ghost Blasters", an interactive attraction, designed by Sally Corporation,
which can also be found at other amusement parks throughout North America.

 The park was designed, built and operated by Bud Hurlbut, who designed several rides at Knott's Berry Farm.

 Castle Park is currently owned and operated by Palace Entertainment.
</item 2>

<item 3>
Anton Schwarzkopf
Anton Schwarzkopf (8 July 1924 – 30 July 2001) was a German engineer of amusement rides, and founder of the Schwarzkopf Industries Company, which built numerous
amusement rides and large roller coasters for both amusement parks and traveling funfairs.
</item 3>

<item 4>
Pretzel Amusement Ride Company
The Pretzel Amusement Ride Company was a famous manufacturer of pretzel dark rides. Pretzel built over 1400 pretzel rides and sold them to carnivals and parks.

 The pretzel ride was invented by Marvin Rempfer.

 Leon Cassidy was Marvin's partner in the Pretzel Amusement Ride Company.

 Both names are on the patent.

 Leon Cassidy patented the single-rail dark ride in 1928 along with Marvin Rempfer.

 The company originated in Tumbling Dam Park on the banks of Sunset Lake in Bridgeton, New Jersey.

 A rider said that ""It felt like I was turned and twisted like a Pretzel"", so the name Pretzel was chosen.

 A large heavy pretzel design was originally affixed to the front of each car to prevent the car from flipping backwards.

 In 1929, a standard Pretzel ride had five cars, 350 feet of track, and was one and a half minutes per ride.

 A pretzel ride sold for $1,200.
</item 4>

<item 5>
Charles I. D. Looff
Charles I. D. Looff was an American master carver and builder of hand-carved carousels and amusement rides.

 Looff built the first carousel at Coney Island in 1876.

 During his lifetime, he built over 40 carousels, several amusements parks, numerous roller coasters and Ferris wheels, and built California's famous Santa
Monica Pier.

 He became famous for creating the unique Coney Island style of carousel carving.

 A carousel museum is located at 2500 Long Beach Blvd, Long Beach, California.
</item 5>

<item 6>
White Cyclone
White Cyclone (ホワイトサイクロン , Howaito Saikuron ) is a wooden roller coaster at Nagashima Spa Land in Mie Prefecture, Japan.

 At 1700 m in length, White Cyclone is the third longest wooden roller coaster in the world, and is the longest wooden roller coaster outside of the United
States.

 Despite its length, White Cyclone is still considerably shorter than the 2479 m Steel Dragon 2000, the world's longest steel roller coaster, which is also at
Nagashima Spa Land.

 In addition to being the third longest wooden roller coaster, White Cyclone is the seventh tallest wooden roller coaster in the world and the fourth tallest
wooden roller coaster outside the United States.

 A single ride on the White Cyclone costs ¥1,000 (approximately $9 USD), and the ride is restricted to those individuals above 1.3 m in height; and those
individuals under 54 years of age.
</item 6>

<item 7>
Batman: Return of the Joker
Batman: Return of the Joker, known in Japan as Dynamite Batman (ダイナマイトバットマン , Dainamaito Battoman ) , is a 1991 platform video game, the follow-up to Sunsoft's
on the Nintendo Entertainment System.

 Unlike that game, which was based on the 1989 Batman film directed by Tim Burton, "Return of the Joker" is entirely self-contained and based more on the modern
comic book iteration of Batman.

 However, Batman mans the Batmobile from the 1989 film.

 A remake of "Return of the Joker", titled Batman: Revenge of the Joker, was released on the Sega Genesis by Ringler Studios in 1992.

 A Super NES version of "Revenge of the Joker" was in development, but never released.
</item 7>

<item 8>
Space Mountain (Magic Kingdom)
Space Mountain is an indoor dark outer space-themed steel roller coaster at the Magic Kingdom theme park at the Walt Disney World Resort in Lake Buena Vista,
Florida.

 Opened on January 15, 1975, Space Mountain is the oldest operating roller coaster in the state of Florida, and is the original version of the iconic attraction
that has since been replicated at all of The Walt Disney Company's Magic Kingdom-style theme parks worldwide, except for the Shanghai Disneyland Resort.

 RCA helped fund Space Mountain's construction and sponsored the ride from 1975 to 1993; FedEx sponsored Space Mountain from 1994 to 2004.
</item 8>

<item 9>
Bandit (Yomiuriland)
Bandit (バンデット , Bandetto ) is a steel roller coaster located at Yomiuriland in the city of Inagi, near Tokyo, Japan.

 Built in 1988 by the TOGO company, it was the fastest roller coaster in the world when it was built (taking the record from American Eagle at Six Flags Great
America).

 It lost the record to Magnum XL-200 at Cedar Point one year later.
</item 9>

<item 10>
Rock 'n' Roller Coaster Starring Aerosmith
Rock 'n' Roller Coaster Starring Aerosmith is an enclosed launched steel roller coaster at Disney's Hollywood Studios at the Walt Disney World Resort and at the
Walt Disney Studios Park in Disneyland Paris (where it is called "Rock 'n' Roller Coaster avec Aerosmith").

 As the attraction's name suggests, the coaster features Aerosmith members, Steven Tyler, Joe Perry, Tom Hamilton, Joey Kramer, and Brad Whitford.
</item 10>

<item 11>
The entries cover roller-coaster history, manufacturers, parks, and attractions. Ice slides preceded French wooden-track coasters; steel coasters are now
widespread. Mack Rides and Japan’s TOGO build amusement rides; Swiss Giovanola supplied Intamin before producing coasters such as Goliath and Titan. Pretzel’s
company built over 1,400 single-rail dark rides. Notable coasters include Bandit, Millennium Force, Disney’s Space Mountains, and White Cyclone. Other
</item 11>

<item 12>
Luna Park, Schenectady
Roughly seven decades before the Skycoaster rides that now dot various United States amusement parks, Luna/Rexford Park featured an aerial swing ride.
</item 12>

<item 13>
Primeval Whirl
Primeval Whirl is a steel wild mouse roller coaster at Disney's Animal Kingdom at the Walt Disney World Resort.

 The ride is a spinning roller coaster purchased from Reverchon Industries.

 The ride is part of Chester and Hester's Dino-Rama, which is itself part of DinoLand U.S.A. It is a roller coaster in the "Mild But Wild Thrills" category.

 It has cars that spin in circles while traveling on tracks, permitting the ride experience to vary greatly each time it is ridden.

 The ride features 13 cars, each seating up to 4 riders.
</item 13>

<item 14>
TOGO
TOGO (株式会社トーゴ , Kabushiki-gaisha Tōgo ) was a Japanese amusement ride company that built roller coasters, giant wheels, carousels, flumes, dark rides, sky
cycles and other amusement rides.
</item 14>

<item 15>
Giovanola
Giovanola Freres SA was one of the prominent thrill ride manufacturers in the world.

 It was well known for thrill rides and also built electrical power stations, water storage tanks, pipelines, highway bridges, and many other steel products.

 The company started out as a small metal forging shop, founded by Joseph Giovanola in 1888.

 It served as a subcontractor to Intamin supplying rides and roller coasters.

 In 1998 Giovanola started marketing directly under the name Giovanola Amusement Rides Worldwide.

 The company was based in Monthey, Switzerland.

 During its last years in business, Giovanola fashioned steel behind the scenes for companies such as Intamin and Bolliger & Mabillard.

 The company also built its own thrill rides and roller coasters from 1998 to 2001.

 Examples of Giovanola roller coasters are Goliath at Six Flags Magic Mountain, Titan at Six Flags Over Texas and Anaconda at South Africa's Gold Reef City.
</item 15>

<item 16>
List of roller coaster rankings
Roller coasters are amusement rides developed for amusement parks and modern theme parks.

 During the 16th and 17th centuries, rides consisting of wooden sleds that took riders down large slides made from ice were popular in Russia.

 The first roller coasters, where the train was attached to a wooden track, first appeared in France in the early 1800s.

 Although wooden roller coasters are still being produced, steel roller coasters are more common and can be found on every continent except Antarctica.
</item 16>

<item 17>
Space Mountain (Disneyland)
Space Mountain (known as Hyperspace Mountain from 2015 to 2017) is an indoor, space-themed roller coaster in Tomorrowland at Disneyland in Anaheim, California.

 Opened on May 27, 1977, it was the second roller coaster built at Disneyland, and was the second of the five versions of Space Mountain built by The Walt
Disney Company.

 Its exterior façade is one of Disneyland's four "mountain" structures that serve as park landmarks.
</item 17>

<item 18>
Millennium Force
Millennium Force is a steel roller coaster built by Intamin at Cedar Point amusement park in Sandusky, Ohio, United States.

 It was the fourteenth roller coaster to be built at the park since Blue Streak opened in 1964.

 Upon completion in 2000, Millennium Force broke six world records and was the world's first Giga Coaster, a roller coaster that exceeds 300 ft in height and
completes a full circuit.

 It was briefly the tallest and fastest in the world until Steel Dragon 2000 opened later the same year.

 The ride is also the third-longest roller coaster in North America after The Beast at Kings Island and Fury 325 at Carowinds.

 It was the first roller coaster to use a cable lift system rather than a traditional chain lift.

 The coaster has a 310 ft , 45-degree lift hill with a 300 ft drop and features two tunnels, three overbanked turns, and four hills.

 It has a top speed of 93 mph .
</item 18>

<item 19>
Space Mountain
Space Mountain is the name of a space-themed indoor roller coaster attraction located at five of the Magic Kingdom-style Disney Parks (all except for Shanghai
Disneyland Park).

 Although all five versions of the attraction are different in nature, all have a similar domed exterior façade that is a landmark for the respective park.

 The first Space Mountain ride opened in 1975 at Walt Disney World Resort in Florida, and similar attractions were then eventually built at the other Disney
parks.
</item 19>

<item 20>
Mack Rides
Mack Rides GmbH & Co KG, also known simply as Mack Rides, is a German company that designs and constructs amusement rides.

 Mack Rides in headquartered in Waldkirch, Baden-Württemberg, Germany.

 Mack Rides is one of the world's oldest amusement industry suppliers and builds all kinds of amusement devices including several types of flat rides, dark
rides, log flumes, tow boat rides and roller coasters.

 The family that owns Mack Rides also owns Europa-Park.
</item 20>
=== END ITEM id=59dcddb6243eef9c ===
