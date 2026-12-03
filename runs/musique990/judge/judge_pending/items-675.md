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

This file has 4 items.

=== ITEM id=e92b9267cb5a9d5d ===
Gold sentences and facts:
Sentence 0: The character was played by Claudia Wells in Back to the Future. However, Wells was not available to film the sequels for personal reasons, and the role was recast to Elisabeth Shue although Wells reprised her role as Jennifer in Back to the Future: The Game as a punk rock version of her character. Consequently, the opening scene of Back to the Future Part II was re-shot with Shue taking Wells' place, rather than using the ending of Back to the Future. In the spin - off Back to the Future: the Animated Series, Jennifer was voiced by Cathy Cavadini.
  Fact 0.0: The character was played by Claudia Wells in Back to the Future.
  Fact 0.1: Claudia Wells was not available to film the sequels of Back to the Future for personal reasons.
  Fact 0.2: The role of the character was recast to Elisabeth Shue.
  Fact 0.3: Claudia Wells reprised her role as Jennifer in Back to the Future: The Game.
  Fact 0.4: In Back to the Future: The Game, Claudia Wells played Jennifer as a punk rock version of her character.
  Fact 0.5: The opening scene of Back to the Future Part II was re-shot with Elisabeth Shue taking the place of Claudia Wells.
  Fact 0.6: The opening scene of Back to the Future Part II was re-shot rather than using the ending of Back to the Future.
  Fact 0.7: The re-shoot of the opening scene was a consequence of the recasting.
  Fact 0.8: In the spin-off Back to the Future: The Animated Series, Jennifer was voiced by Cathy Cavadini.
Sentence 1: Marty Jr. and Marlene McFly (both portrayed by Michael J. Fox) are Marty McFly and Jennifer Parker's future fraternal twin son and daughter in Part II.
  Fact 1.0: Marty Jr. is portrayed by Michael J. Fox.
  Fact 1.1: Marlene McFly is portrayed by Michael J. Fox.
  Fact 1.2: Marty Jr. and Marlene McFly are the future fraternal twin son and daughter of Marty McFly and Jennifer Parker in Part II.

Retrieved items:
<item 1>
Journey 2: The Mysterious Island
Vanessa Hudgens as Kailani Laguatan Gabato's daughter whom Sean falls in love with and who is part of the father - daughter tour guide team.
</item 1>

<item 2>
Back to the Future Part II
Back to the Future Part II is a 1989 American science fiction film directed by Robert Zemeckis and written by Bob Gale. It is the sequel to the 1985 film Back
to the Future and the second installment in the Back to the Future trilogy. The film stars Michael J. Fox, Christopher Lloyd, Thomas F. Wilson, and Lea
Thompson. In the plot, Marty McFly (Fox) and his friend Dr. Emmett ``Doc ''Brown (Lloyd) travel to 2015, where bully Biff Tannen (Wilson) steals Doc's DeLorean
time machine and uses it to alter history for the worse.
</item 2>

<item 3>
Back to the Future Part II
On October 26, 1985, Dr. Emmett Brown arrives in his flying time machine and persuades Marty McFly and his girlfriend, Jennifer Parker, to come back to the
future with him to help their future children. Biff Tannen witnesses their departure. They arrive on October 21, 2015, where Doc electronically knocks out
Jennifer and leaves her asleep in an alley, explaining that she should not have too much knowledge of future events. He has Marty pose as his own son and
lookalike Marty Jr. to refuse an offer to participate in a robbery with Biff's grandson Griff, thus saving both of Marty's children from prison.
</item 3>

<item 4>
Elisabeth Shue
Elisabeth Judson Shue (born October 6, 1963) is an American actress, known for her roles in the films The Karate Kid (1984), Adventures in Babysitting (1987),
Cocktail (1988), Back to the Future Part II (1989), Back to the Future Part III (1990), Soapdish (1991), Leaving Las Vegas (1995), The Saint (1997), and Hollow
Man (2000). She has won several acting awards and has been nominated for an Academy Award, a Golden Globe and a BAFTA. She starred as Julie Finlay in the CBS
police drama CSI: Crime Scene Investigation from 2012 to 2015.
</item 4>

<item 5>
Back to the Future
Back to the Future is a 1985 American science - fiction adventure comedy film directed by Robert Zemeckis and written by Zemeckis and Bob Gale. It stars Michael
J. Fox as teenager Marty McFly, who is sent back in time to 1955, where he meets his future parents in high school and accidentally becomes his mother's
romantic interest. Christopher Lloyd portrays the eccentric scientist Dr. Emmett ``Doc ''Brown, Marty's friend who helps him repair the damage to history by
helping Marty cause his parents to fall in love. Marty and Doc must also find a way to return Marty to 1985.
</item 5>

<item 6>
Linda Cardellini
Linda Edna Cardellini (born June 25, 1975) is an American actress. She is known for her roles as Lindsay Weir on Freaks and Geeks, Samantha Taggart on ER, Velma
Dinkley in the live - action Scooby - Doo feature films, Sylvia Rosen, a neighbor of Don Draper's on the AMC drama series Mad Men, Meg Rayburn on the Netflix
original series Bloodline, Cassie in Brokeback Mountain, and Laura Barton in Avengers: Age of Ultron. She is also known for voicing roles in animated projects
such as CJ in Regular Show, Marcy ``Hot Dog Water ''Fleach in Scooby - Doo! Mystery Incorporated, Wendy Corduroy in Gravity Falls, and Megan in Sanjay and
Craig.
</item 6>

<item 7>
Linda Cardellini
Linda Edna Cardellini / kɑːrdɛlɪni / kar - DEL - i - NEE (born June 25, 1975) is an American actress. She is known for her roles as Lindsay Weir on Freaks and
Geeks, Samantha Taggart on ER, Velma Dinkley in the live - action Scooby - Doo feature films, Sylvia Rosen, a neighbor of Don Draper's on the AMC drama series
Mad Men, Meg Rayburn on the Netflix original series Bloodline, Cassie in Brokeback Mountain, and Laura Barton in Avengers: Age of Ultron. She is also known for
voicing roles in animated projects such as CJ in Regular Show, Marcy ``Hot Dog Water ''Fleach in Scooby - Doo! Mystery Incorporated, Wendy Corduroy in Gravity
Falls, and Megan in Sanjay and Craig.
</item 7>

<item 8>
List of Back to the Future characters
George Douglas McFly (portrayed by Crispin Glover in Back to the Future and by Jeffrey Weissman in Back to the Future Part II and Back to the Future Part III
and voiced by Michael X. Sommers in Back to the Future: The Game) is the father of Marty, Linda and Dave from the union with his wife Lorraine Baines McFly.
Although he is one of the main characters in the first movie, George only makes cameos in Back to the Future Part II and Back to the Future Part III.
</item 8>

<item 9>
Marty McFly
Martin Seamus ``Marty ''McFly is a fictional character and the main protagonist of the Back to the Future trilogy. He is portrayed by actor Michael J. Fox.
Marty also appears in the animated series, where he was voiced by David Kaufman. In the videogame by Telltale Games, he is voiced by A.J. Locascio; in addition,
Fox voiced Marty's future counterparts at the end of the game. In 2008, Marty McFly was selected by Empire magazine as the 12th Greatest Movie Character of All
Time.
</item 9>

<item 10>
Back to the Future
Back to the Future was released on July 3, 1985 and it grossed over $381 million worldwide, becoming the highest - grossing film of 1985. It won the Hugo Award
for Best Dramatic Presentation, the Saturn Award for Best Science Fiction Film, and the Academy Award for Best Sound Effects Editing. It received three Academy
Award nominations, five BAFTA nominations, and four Golden Globe nominations, including Best Motion Picture (Musical or Comedy). In 2007, the Library of
Congress selected it for preservation in the National Film Registry, and in June 2008 the American Film Institute's special AFI's 10 Top 10 designated it the
10th - best science fiction film. The film began a franchise including two sequels, Back to the Future Part II (1989) and Back to the Future Part III (1990), an
animated series, theme park ride, and several video games.
</item 10>

<item 11>
Back to the Future (soundtrack)
Back to the Future: Music from the Motion Picture Soundtrack is the soundtrack album to the film of the same name. It was released on July 8, 1985 by MCA
Records. The album included two tracks culled from Alan Silvestri's compositions for the film, two tracks from Huey Lewis and the News, two songs played by the
fictional band Marvin Berry and The Starlighters, one played by Marty McFly and The Starlighters, and two pop songs that are only very briefly heard in the
background of the film.
</item 11>

<item 12>
Claudia Wells
Claudia Grace Wells (born July 5, 1966) is an American actress best known for her role as Jennifer Parker in the film Back to the Future (1985).
</item 12>

<item 13>
Back to the Future Part II
Back to the Future Part II is a 1989 American science - fiction adventure comedy film directed by Robert Zemeckis and written by Bob Gale. It is the sequel to
the 1985 film Back to the Future and the second installment in the Back to the Future trilogy. The film stars Michael J. Fox, Christopher Lloyd, Thomas F.
Wilson, and Lea Thompson and continues immediately following the original film. After repairing the damage to history done by his previous time travel
adventures, Marty McFly (Fox) and his friend Dr. Emmett ``Doc ''Brown (Lloyd) travel to 2015 to prevent McFly's future son from ending up imprisoned. However,
their presence allows Biff Tannen (Wilson) to steal Doc's DeLorean time machine and travel to 1955, where he alters history by making his younger self wealthy.
</item 13>

<item 14>
List of Back to the Future characters
Marty (Jr.) and Marlene McFly (both portrayed by Michael J. Fox) are Marty McFly and Jennifer Parker's future fraternal twin son and daughter in Part II.
</item 14>

<item 15>
List of Back to the Future characters
Marty Jr. and Marlene McFly (both portrayed by Michael J. Fox) are Marty McFly and Jennifer Parker's future fraternal twin son and daughter in Part II.
</item 15>

<item 16>
Jenna Boyd
Jenna Boyd was born in Bedford, Texas and moved with her parents and younger brother Cayden (also an actor) to Los Angeles to pursue her acting career. After a
few small roles on television and film, Boyd's big break came when she was cast in The Missing, alongside Cate Blanchett and Evan Rachel Wood. Boyd's
performance was praised in critical reviews of this film, although the film itself was not particularly well received. Previously she had been in Dickie
Roberts: Former Child Star playing the daughter of a family hired by the title character (David Spade) to help him recapture his childhood. In 2005 Boyd played
the Leukemia - suffering Bailey Graffman in The Sisterhood of the Traveling Pants. Her recent roles include the Lifetime miniseries The Gathering in which she
played the daughter of a doctor (Peter Gallagher) searching for his wife and in the Ghost Whisperer episode ``Children of Ghosts ''she played a troubled
teenager living in a foster home. In 2017, she played Paige Hardaway, the`` practice girlfriend'' of the autistic main character, Sam Gardner, in the Netflix
Original Series Atypical.
</item 16>

<item 17>
Back to the Future (franchise)
The "Back to the Future" franchise is an American science fiction–adventure comedy film series written and directed by Robert Zemeckis, produced by Bob Gale and
Neil Canton for Steven Spielberg's Amblin Entertainment, and distributed by Universal Pictures. The franchise follows the adventures of a high school student,
Marty McFly (Michael J. Fox), and an eccentric scientist, Dr. Emmett L. Brown (Christopher Lloyd), as they use a DeLorean time machine to time travel to
different periods in the history of Hill Valley, California.
</item 17>

<item 18>
List of Back to the Future characters
The character was played by Claudia Wells in Back to the Future. However, Wells was not available to film the sequels for personal reasons, and the role was
recast to Elisabeth Shue although Wells reprised her role as Jennifer in Back to the Future: The Game as a punk rock version of her character. Consequently, the
opening scene of Back to the Future Part II was re-shot with Shue taking Wells' place, rather than using the ending of Back to the Future. In the spin - off
Back to the Future: the Animated Series, Jennifer was voiced by Cathy Cavadini.
</item 18>

<item 19>
Jenna Boyd
Jenna Boyd was born in Bedford, Texas and moved with her parents and younger brother Cayden (also an actor) to Los Angeles to pursue her acting career. After a
few small roles on television and film, Boyd's big break came when she was cast in The Missing, alongside Cate Blanchett and Evan Rachel Wood. Boyd's
performance was praised in critical reviews of this film, although the film itself was not particularly well received. Previously she had been in Dickie
Roberts: Former Child Star playing the daughter of a family hired by the title character (David Spade) to help him recapture his childhood. In 2005 Boyd played
the Leukemia - suffering Bailey Graffman in The Sisterhood of the Traveling Pants. Her recent roles include the Lifetime miniseries The Gathering in which she
played the daughter of a doctor (Peter Gallagher) searching for his wife and in the Ghost Whisperer episode ``Children of Ghosts ''she played a troubled
teenager living in a foster home. In 2017, she played Paige Hardaway, the`` practice girlfriend'' of the autistic main character, Sam Gardener, in the Netflix
Original Series Atypical.
</item 19>

<item 20>
Marty McFly
Marty McFly is the youngest of three children of George McFly and Lorraine Baines-McFly. He has a brother, Dave McFly, and a sister, Linda McFly. In addition,
he has an uncle, Joey, who is serving a prison sentence in 1985 and is denied parole.
</item 20>
=== END ITEM id=e92b9267cb5a9d5d ===

=== ITEM id=47d60731c17332cf ===
Gold sentences and facts:
Sentence 0: To compete with the popular Family Computer in Japan, NEC Home Electronics launched the PC Engine in 1987, and Sega Enterprises followed suit with the Mega Drive in 1988. The two platforms were later launched in North America in 1989 as the TurboGrafx-16 and the Genesis respectively. Both systems were built on 16-bit architectures and offered improved graphics and sound over the 8-bit NES. However, it took several years for Sega's system to become successful. Nintendo executives were in no rush to design a new system, but they reconsidered when they began to see their dominance in the market slipping.
  Fact 0.0: NEC Home Electronics launched the PC Engine in 1987 to compete with the popular Family Computer in Japan.
  Fact 0.1: Sega Enterprises followed suit with the Mega Drive in 1988.
  Fact 0.2: The PC Engine and the Mega Drive were later launched in North America in 1989 as the TurboGrafx-16 and the Genesis respectively.
  Fact 0.3: Both the PC Engine and the Mega Drive were built on 16-bit architectures.
  Fact 0.4: Both systems offered improved graphics and sound over the 8-bit NES.
  Fact 0.5: It took several years for Sega's system to become successful.
  Fact 0.6: Nintendo executives were in no rush to design a new system.
  Fact 0.7: Nintendo executives reconsidered when they began to see their dominance in the market slipping.
Sentence 1: NFL is a 1989 football video game, developed by Atlus and published by LJN exclusively for the Nintendo Entertainment System.
  Fact 1.0: NFL is a 1989 football video game.
  Fact 1.1: NFL was developed by Atlus.
  Fact 1.2: NFL was published by LJN.
  Fact 1.3: NFL was published exclusively for the Nintendo Entertainment System.
Sentence 2: Professional sports teams in Southern California include teams from the NFL (Los Angeles Rams, San Diego Chargers); NBA (Los Angeles Lakers, Los Angeles Clippers); MLB (Los Angeles Dodgers, Los Angeles Angels of Anaheim, San Diego Padres); NHL (Los Angeles Kings, Anaheim Ducks); and MLS (LA Galaxy).
  Fact 2.0: Professional sports teams in Southern California include the NFL teams Los Angeles Rams and San Diego Chargers.
  Fact 2.1: Professional sports teams in Southern California include the NBA teams Los Angeles Lakers and Los Angeles Clippers.
  Fact 2.2: Professional sports teams in Southern California include the MLB teams Los Angeles Dodgers, Los Angeles Angels of Anaheim, and San Diego Padres.
  Fact 2.3: Professional sports teams in Southern California include the NHL teams Los Angeles Kings and Anaheim Ducks.
  Fact 2.4: Professional sports teams in Southern California include the MLS team LA Galaxy.
Sentence 3: The Nintendo Entertainment System (also abbreviated as NES) is an 8-bit home video game console that was developed and manufactured by Nintendo. It was initially released in Japan as the Family Computer (Japanese: ファミリーコンピュータ, Hepburn: Famirī Konpyūta?) (also known by the portmanteau abbreviation Famicom (ファミコン, Famikon?) and abbreviated as FC) on July 15, 1983, and was later released in North America during 1985, in Europe during 1986, and Australia in 1987. In South Korea, it was known as the Hyundai Comboy (현대 컴보이 Hyeondae Keomboi) and was distributed by SK Hynix which then was known as Hyundai Electronics. It was succeeded by the Super Nintendo Entertainment System.
  Fact 3.0: The Nintendo Entertainment System, also abbreviated as NES, is an 8-bit home video game console.
  Fact 3.1: Nintendo developed and manufactured the Nintendo Entertainment System.
  Fact 3.2: The NES was initially released in Japan as the Family Computer on July 15, 1983.
  Fact 3.3: The Family Computer was also known by the portmanteau abbreviation Famicom and abbreviated as FC.
  Fact 3.4: The NES was later released in North America during 1985.
  Fact 3.5: The NES was released in Europe during 1986.
  Fact 3.6: The NES was released in Australia in 1987.
  Fact 3.7: In South Korea, the NES was known as the Hyundai Comboy.
  Fact 3.8: In South Korea, the Hyundai Comboy was distributed by SK Hynix, which was then known as Hyundai Electronics.
  Fact 3.9: The NES was succeeded by the Super Nintendo Entertainment System.

Retrieved items:
<item 1>
Bill Goldberg
Goldberg earned a scholarship to play for the University of Georgia Bulldogs football team where he served as a defensive tackle. He was taken by the Los
Angeles Rams in the 11th round, with the 302nd overall selection, in the 1990 NFL draft.
</item 1>

<item 2>
Super Bowl
Super Bowl The generic Super Bowl logo used since Super Bowl XLV in 2011, showcasing the Vince Lombardi Trophy. First played January 15, 1967; 51 years ago
(1967 - 01 - 15) Trophy Vince Lombardi Trophy Recent and upcoming games 2017 season Super Bowl LII U.S. Bank Stadium (February 4, 2018) 2018 season Super Bowl
LIII Mercedes - Benz Stadium (February 3, 2019)
</item 2>

<item 3>
Los Angeles Memorial Coliseum
The Los Angeles Memorial Coliseum is an American outdoor sports stadium located in the Exposition Park neighborhood of Los Angeles, California, United States.
The stadium serves as the home to the University of Southern California (USC) Trojans football team, and as the temporary home of the Los Angeles Rams of the
National Football League (NFL). The Coliseum was home to the Rams from 1946 to 1979, when they moved to Anaheim Stadium in Anaheim, California, and is serving
as their home stadium again until the completion of Los Angeles Stadium at Hollywood Park in Inglewood, California. The facility has a permanent seating
capacity of 93,607 for USC football and Rams games, making it the largest football stadium in the Pac - 12 Conference and the NFL.
</item 3>

<item 4>
Genesis Motor
Genesis Motors is the luxury vehicle division of the South Korean vehicle manufacturer Hyundai Motor Group. Initially envisioned along with the plan for
Hyundai's new luxury sedan Hyundai Genesis in 2004, the Genesis brand was officially announced as a standalone marque on 4 November 2015.
</item 4>

<item 5>
History of the Los Angeles Rams
The Los Angeles Rams are a professional American football team that play in the National Football League (NFL). The Rams franchise was founded in 1936 as the
Cleveland Rams in the short - lived second American Football League before joining the NFL the next year. In 1946, the franchise moved to Los Angeles. The Rams
franchise remained in the metro area until 1994, when they moved to St. Louis, and were known as the St. Louis Rams from 1995 to 2015. The Rams franchise
returned to Los Angeles in 2016. This article chronicles the franchise's history during their time in Los Angeles, from playing at the Los Angeles Memorial
Coliseum between 1946 and 1979, to playing at Anaheim Stadium (now known as Angel Stadium of Anaheim) in Anaheim from 1980 to 1994, and its return to Southern
California beginning with the 2016 season.
</item 5>

<item 6>
Sega Genesis
The Sega Genesis, known as the Mega Drive in regions outside of North America, is a 16 - bit home video game console developed and sold by Sega. The Genesis was
Sega's third console and the successor to the Master System. Sega released the console as the Mega Drive in Japan in 1988, followed by North America as the
Genesis in 1989. In 1990, the console was distributed as the Mega Drive by Virgin Mastertronic in Europe, Ozisoft in Australasia, and Tectoy in Brazil. In South
Korea, the systems were distributed by Samsung as the Super Gam * Boy and later the Super Aladdin Boy.
</item 6>

<item 7>
Atlanta Falcons
The Falcons moved into their new home, the Mercedes - Benz Stadium, this season. Their first game ever played at the new stadium was a preseason loss to the
Arizona Cardinals. The first regular season game at the new stadium was a rematch of the 2016 -- 17 NFC Championship, with Atlanta defeating Green Bay 34 -- 23.
Their first loss of the season was a 23 -- 17 home defeat to the Buffalo Bills in week 4. The team returned to the playoffs with a 10 - 6 record (albeit with a
third - place finish in the NFC South). The Falcons defeated the Los Angeles Rams 26 - 13 in the Wild Card round, but their 2017 season came to an end a week
later in the Divisional Playoff round at the hands of the eventual Super Bowl champion Philadelphia Eagles 15 - 10.
</item 7>

<item 8>
Super Bowl XIV
Super Bowl XIV was an American football game between the National Football Conference (NFC) champion Los Angeles Rams and the American Football Conference (AFC)
champion Pittsburgh Steelers to decide the National Football League (NFL) champion for the 1979 season. The Steelers defeated the Rams by the score of 31–19,
becoming the first team to win four Super Bowls. The game was played on January 20, 1980, at the Rose Bowl in Pasadena, California, and was attended by a Super
Bowl record 103,985 spectators. This also became the first Super Bowl where the game was coincidentally played in the home market of one of the participants, as
Pasadena is about northeast of Downtown Los Angeles. It was the last time the Rams made the Super Bowl while based in Los Angeles until LIII in 2018.
</item 8>

<item 9>
Exhibition game
The Arena Football League briefly had a two-game exhibition season in the early 2000s, a practice that ended in 2003 with a new television contract. Exhibition
games outside of a structured season are relatively common among indoor American football leagues; because teams switch leagues frequently at that level of
play, it is not uncommon to see some of the smaller leagues schedule exhibition games against teams that are from another league, about to join the league as a
probational franchise, or a semi-pro outdoor team to fill holes in a schedule.
</item 9>

<item 10>
Chicago Cubs
In 1984, each league had two divisions, East and West. The divisional winners met in a best-of-5 series to advance to the World Series, in a "2–3" format, first
two games were played at the home of the team who did not have home field advantage. Then the last three games were played at the home of the team, with home
field advantage. Thus the first two games were played at Wrigley Field and the next three at the home of their opponents, San Diego. A common and unfounded myth
is that since Wrigley Field did not have lights at that time the National League decided to give the home field advantage to the winner of the NL West. In fact,
home field advantage had rotated between the winners of the East and West since 1969 when the league expanded. In even numbered years, the NL West had home
field advantage. In odd numbered years, the NL East had home field advantage. Since the NL East winners had had home field advantage in 1983, the NL West
winners were entitled to it.
</item 10>

<item 11>
Arena Football League
For the 2013 season, the league's new national broadcast partner was the CBS Sports Network. CBSSN would air 19 regular season games and two playoff games. CBS
would also air the ArenaBowl, marking the first time since 2008 that the league's finale aired on network television. Regular season CBSSN broadcast games are
usually on Saturday nights. As the games are being shown live, the start times are not uniform as with most football broadcast packages, but vary with the time
zone in which the home team is located. This means that the AFL may appear either prior to or following the CBSSN's featured Major League Lacrosse game.
</item 11>

<item 12>
NFL (video game)
NFL is a 1989 football video game, developed by Atlus and published by LJN exclusively for the Nintendo Entertainment System.
</item 12>

<item 13>
Arena Football League
The practice of playing one or two preseason exhibition games by each team before the start of the regular season was discontinued when the NBC contract was
initiated, and the regular season was extended from 14 games, the length that it had been since 1996, to 16 from 2001 to 2010, and since 2016. From 2011 to
2015, the regular season league expanded to 18 games, with each team having two bye weeks and the option of two preseason games.
</item 13>

<item 14>
Super Nintendo Entertainment System
During the NES era, Nintendo maintained exclusive control over titles released for the system—the company had to approve every game, each third-party developer
could only release up to five games per year (but some third parties got around this by using different names, for example Konami's "Ultra Games" brand), those
games could not be released on another console within two years, and Nintendo was the exclusive manufacturer and supplier of NES cartridges. However,
competition from Sega's console brought an end to this practice; in 1991, Acclaim began releasing games for both platforms, with most of Nintendo's other
licensees following suit over the next several years; Capcom (which licensed some games to Sega instead of producing them directly) and Square were the most
notable holdouts.
</item 14>

<item 15>
Super Nintendo Entertainment System
To compete with the popular Family Computer in Japan, NEC Home Electronics launched the PC Engine in 1987, and Sega Enterprises followed suit with the Mega
Drive in 1988. The two platforms were later launched in North America in 1989 as the TurboGrafx-16 and the Genesis respectively. Both systems were built on
16-bit architectures and offered improved graphics and sound over the 8-bit NES. However, it took several years for Sega's system to become successful. Nintendo
executives were in no rush to design a new system, but they reconsidered when they began to see their dominance in the market slipping.
</item 15>

<item 16>
Nintendo Entertainment System
This was an average figure, with some publishers receiving much higher amounts and others almost none. GameSpy noted that Nintendo's "iron-clad terms" made the
company many enemies during the 1980s. Some developers tried to circumvent the five game limit by creating additional company brands like Konami's Ultra Games
label; others tried circumventing the 10NES chip.
</item 16>

<item 17>
Arena Football League
Jim Foster, a promotions manager with the National Football League, conceived of indoor football while watching an indoor soccer match at Madison Square Garden
in 1981. While at the game, he wrote his idea on a 9x12 envelope, with sketches of the field and notes on gameplay. He presented the idea to a few friends at
the NFL offices, where he received praise and encouragement for his concept. After solidifying the rules and a business plan, and supplemented with sketches by
a professional artist, Foster presented his idea to various television networks. He reached an agreement with NBC for a "test game".
</item 17>

<item 18>
World Series Baseball (video game)
Sega Sports' World Series Baseball, or simply World Series Baseball, is a sports game developed by BlueSky Software and published by Sega for the Genesis/Mega
Drive and Game Gear. It is the first game in the series and was originally released in 1994. A version for the Sega 32X, "World Series Baseball starring Deion
Sanders", would follow in 1995.
</item 18>

<item 19>
Super Nintendo Entertainment System
The rivalry between Nintendo and Sega resulted in what has been described as one of the most notable console wars in video game history, in which Sega
positioned the Genesis as the "cool" console, with more mature titles aimed at older gamers, and edgy advertisements that occasionally attacked the competition.
Nintendo however, scored an early public relations advantage by securing the first console conversion of Capcom's arcade classic Street Fighter II for SNES,
which took over a year to make the transition to Genesis. Despite the Genesis's head start, much larger library of games, and lower price point, the Genesis
only represented an estimated 60% of the American 16-bit console market in June 1992, and neither console could maintain a definitive lead for several years.
Donkey Kong Country is said to have helped establish the SNES's market prominence in the latter years of the 16-bit generation, and for a time, maintain against
the PlayStation and Saturn. According to Nintendo, the company had sold more than 20 million SNES units in the U.S. According to a 2014 Wedbush Securities
report based on NPD sales data, the SNES ultimately outsold the Genesis in the U.S. market.
</item 19>

<item 20>
Southern California
Professional sports teams in Southern California include teams from the NFL (Los Angeles Rams, San Diego Chargers); NBA (Los Angeles Lakers, Los Angeles
Clippers); MLB (Los Angeles Dodgers, Los Angeles Angels of Anaheim, San Diego Padres); NHL (Los Angeles Kings, Anaheim Ducks); and MLS (LA Galaxy).
</item 20>
=== END ITEM id=47d60731c17332cf ===

=== ITEM id=eb331133214141c8 ===
Gold sentences and facts:
Sentence 0: Kevin Drew (born September 9, 1976) is a Canadian musician and songwriter who, together with Brendan Canning, founded the expansive Toronto baroque-pop collective Broken Social Scene. He was also part of the lesser-known KC Accidental, which consisted of Drew and Charles Spearin, another current member of Broken Social Scene.
  Fact 0.0: Kevin Drew was born September 9, 1976.
  Fact 0.1: Kevin Drew is a Canadian musician and songwriter.
  Fact 0.2: Kevin Drew, together with Brendan Canning, founded the expansive Toronto baroque-pop collective Broken Social Scene.
  Fact 0.3: Kevin Drew was part of the lesser-known KC Accidental.
  Fact 0.4: KC Accidental consisted of Kevin Drew and Charles Spearin.
  Fact 0.5: Charles Spearin is another current member of Broken Social Scene.
Sentence 1: The Toronto Coach Terminal is the central bus station for inter-city services in Toronto, Ontario, Canada. It is located at 610 Bay Street, in the city's Downtown. The terminal is owned by Toronto Coach Terminal Inc., a wholly owned subsidiary of the Toronto Transit Commission (TTC). The TTC managed the station directly until July 8, 2012, when it was leased out in its entirety to bus lines Coach Canada and Greyhound Canada for $1.2 million annually. Opened in 1931 as the Gray Coach Terminal, the Art Deco style terminal was home base for Gray Coach, an interurban bus service then owned by the TTC. It replaced an earlier open air terminal, Gray Line Terminal.
  Fact 1.0: The Toronto Coach Terminal is the central bus station for inter-city services in Toronto, Ontario, Canada.
  Fact 1.1: The Toronto Coach Terminal is located at 610 Bay Street, in the city's Downtown.
  Fact 1.2: The Toronto Coach Terminal is owned by Toronto Coach Terminal Inc.
  Fact 1.3: Toronto Coach Terminal Inc. is a wholly owned subsidiary of the Toronto Transit Commission (TTC).
  Fact 1.4: The TTC managed the station directly until July 8, 2012.
  Fact 1.5: On July 8, 2012, the TTC leased the station in its entirety to bus lines Coach Canada and Greyhound Canada.
  Fact 1.6: The lease to Coach Canada and Greyhound Canada was for $1.2 million annually.
  Fact 1.7: The Toronto Coach Terminal opened in 1931 as the Gray Coach Terminal.
  Fact 1.8: The Art Deco style Gray Coach Terminal was home base for Gray Coach.
  Fact 1.9: Gray Coach was an interurban bus service then owned by the TTC.
  Fact 1.10: The Gray Coach Terminal replaced an earlier open air terminal, Gray Line Terminal.
Sentence 2: Spirit If... is the debut solo album by Broken Social Scene co-founder Kevin Drew. It was released on September 18, 2007. The album is the first in a series entitled "Broken Social Scene Presents:", with each album in the series being a particular member's solo efforts, assisted by fellow Broken Social Scene members. Brendan Canning's album "Something for All of Us", the second in the series, was released in 2008.
  Fact 2.0: Spirit If... is the debut solo album by Broken Social Scene co-founder Kevin Drew.
  Fact 2.1: Spirit If... was released on September 18, 2007.
  Fact 2.2: Spirit If... is the first album in a series entitled 'Broken Social Scene Presents:'.
  Fact 2.3: Each album in the series is a particular member's solo effort, assisted by fellow Broken Social Scene members.
  Fact 2.4: Brendan Canning's album 'Something for All of Us' is the second album in the series.
  Fact 2.5: Brendan Canning's album 'Something for All of Us' was released in 2008.

Retrieved items:
<item 1>
Stayin' Alive
The music video for the song is of a completely different concept from Saturday Night Fever. It depicts the group singing the song on an abandoned subway
terminal set at MGM Studios, directly adjacent to the one where Sgt. Pepper's Lonely Hearts Club Band was being filmed at the same time. This set featured
buildings and a train station, among others.
</item 1>

<item 2>
Studio 60 on the Sunset Strip
The series takes place behind the scenes of a live sketch comedy show (also called "Studio 60 on the Sunset Strip" or "Studio 60") on the fictional television
network NBS (National Broadcasting System), whose format is similar to that of NBC's "Saturday Night Live". National Broadcasting System is owned by the TMG
Corporation. The show-within-a-show is run by executive producers Matt Albie (Matthew Perry) and Danny Tripp (Bradley Whitford). Matt serves as the head writer
and Danny produces the show.
</item 2>

<item 3>
José Antunes Sobrinho
In the original city plan, the interstate buses should also stop at the Central Station. Because of the growth of Brasília (and corresponding growth in the bus
fleet), today the interstate buses leave from the older interstate station (called Rodoferroviária), located at the western end of the Eixo Monumental. The
Central Bus Station also contains a main metro station. A new bus station was opened in July 2010. It is on Saída Sul (South Exit) near Parkshopping Mall and
with its metro station, and it's also an inter-state bus station, used only to leave the Federal District.
</item 3>

<item 4>
Scratchie Records
Initially, Scratchie was based in Chicago and had distribution through Mercury Records, but a year of legal wrangling ended the pact after Universal merged with
Mercury's parent company, Polygram. Scratchie then signed a deal with New Line and moved to New York City.
</item 4>

<item 5>
Hyundai Global 900
The Hyundai Global 900 (hangul:현대 글로벌900) is a heavy-duty bus built by Hyundai Motor Company. It was primarily available as short-body city bus and tourist
buses.
</item 5>

<item 6>
Hellos and Goodbyes
Hellos & Goodbyes by Buck-O-Nine was released in 2000 on Offramp Records, and consists of fifteen tracks recorded at a live performance in Japan in 1999, plus
five previously unreleased studio tracks. This album features drummer Jeff Hawthorne, who became the band's permanent drummer in 1998, and bassist John Bell,
who joined the band just a few weeks prior to their tour of Japan. In fact, Bell's first live performances with the band were on this tour. The studio tracks
were recorded later in 1999, at the same studio where "Libido" was recorded. Offramp Records was a label started by singer Jon Pebsworth and his wife Laura. The
label also released an album by The Scrimmage Heroes, band Buck-O-Nine toured with on its last U.S. tour. The tour ended prematurely when John Bell became ill
and required emergency surgery.
</item 6>

<item 7>
Stansted Transit
Stansted Transit Buses Ltd was a bus operating company based in Braintree, with an outstation at Saffron Walden, United Kingdom.
</item 7>

<item 8>
The Horse That Bud Bought
The Horse That Bud Bought is the fourth studio album from heavy metal band Galactic Cowboys. The album title comes from the lyrics to the song "Oregon". The
song is derived from real life events where bassist Monty Colvin and his family (mother and father) sold all of their worldly goods and joined a cult that lived
in a commune up in the mountains of Oregon. The cult leader was upset that Monty's father had bought him a horse and told him he had to give it to the whole
"family".
</item 8>

<item 9>
America's Got Talent
During seasons one through six (2006 -- 11), the live shows were filmed at Stage 36 of CBS Television City in Los Angeles. In season seven (2012), the live
shows were held at the New Jersey Performing Arts Center in Newark. From seasons eight through ten (2013 -- 15), live performances were held at Radio City Music
Hall in New York. From season eleven (2016) onwards the live shows are being held at the Dolby Theatre.
</item 9>

<item 10>
Vince Herman
Vince Herman is a guitarist and singer and songwriter best known for being one of the founding members of Leftover Salmon. Leftover Salmon started in 1989 as
somewhat of a melding of the Left Hand String Band and the Salmonheads, and became more and more popular over the sixteen years that followed. The band decided
to go their separate ways in 2005, but still play together (billed as Leftover Salmon) on occasion. Since the hiatus, Herman formed a new band named Great
American Taxi, who released their debut album in 2007. GAT toured extensively and garnered a following, with hijinx such as joining Peter Rowan on stage,
playing a Ficus tree for Moonalice. Often when finishing the first jam of the night he tells the crowd "I feel a hell of a lot more like I do now than I did a
few minutes ago". Vince toured with GAT until the Leftover Salmon tours called Vince away in 2013. Rumor has it you can find him playing in Oregon these days.
Great American Taxi is an ever evolving band with the likes of Todd Snider and Tim Carbone taking the stage since Vince's departure.
</item 10>

<item 11>
Boston
Various LGBT publications serve the city's large LGBT (lesbian, gay, bisexual and transgender) community such as The Rainbow Times, the only minority and
lesbian-owned LGBT newsmagazine. Founded in 2006, The Rainbow Times is now based out of Boston, but serves all of New England.
</item 11>

<item 12>
Bussen Trafikkselskap
Bussen Trafikkselskap was a Norwegian bus company that operated the "yellow" city bus in Kristiansand and surrounding areas Vennesla, Søgne and Songdalen. The
company had about 300 employees and operates on contract with Vest-Agder Kollektivtrafikk. Nettbuss Sør (blue buses) took over the local buses in Kristiansand
01.01.2011.
</item 12>

<item 13>
Kanye West
The funeral and burial for Donda West was held in Oklahoma City on November 20, 2007. West played his first concert following the funeral at The O2 in London on
November 22. He dedicated a performance of "Hey Mama", as well as a cover of Journey's "Don't Stop Believin'", to his mother, and did so on all other dates of
his Glow in the Dark tour.
</item 13>

<item 14>
Cleveland Brown
In the earlier seasons of Family Guy, Cleveland frequently appeared alongside his wife Loretta Brown (voiced by Alex Borstein), until their divorce was
portrayed in the Family Guy season 4 episode ``The Cleveland -- Loretta Quagmire ''. The pilot episode of The Cleveland Show depicts Cleveland's farewell to the
familiar characters and settings of Family Guy. The Cleveland Show establishes its setting of Stoolbend, Virginia as Cleveland's childhood home town, and
introduces a new family and set of characters supporting Cleveland as lead. Following The Cleveland Show's cancellation in 2013, Cleveland returned to Family
Guy.
</item 14>

<item 15>
Philadelphia
Philadelphia is also a major hub for Greyhound Lines, which operates 24-hour service to points east of the Mississippi River. Most of Greyhound's services in
Philadelphia operate to/from the Philadelphia Greyhound Terminal, located at 1001 Filbert Street in Center City Philadelphia. In 2006, the Philadelphia
Greyhound Terminal was the second busiest Greyhound terminal in the United States, after the Port Authority Bus Terminal in New York. Besides Greyhound, six
other bus operators provide service to the Center City Greyhound terminal: Bieber Tourways, Capitol Trailways, Martz Trailways, Peter Pan Bus Lines, Susquehanna
Trailways, and the bus division for New Jersey Transit. Other services include Megabus and Bolt Bus.
</item 15>

<item 16>
Spirit If...
Spirit If... is the debut solo album by Broken Social Scene co-founder Kevin Drew. It was released on September 18, 2007. The album is the first in a series
entitled "Broken Social Scene Presents:", with each album in the series being a particular member's solo efforts, assisted by fellow Broken Social Scene
members. Brendan Canning's album "Something for All of Us", the second in the series, was released in 2008.
</item 16>

<item 17>
Life, Love & Hope
Life, Love & Hope is the sixth studio album by American rock band Boston. It was released on December 3, 2013 by Frontiers Records, making it their first studio
album in eleven years. It is the first album released following the death of Brad Delp. Delp recorded vocals on the songs "Didn't Mean to Fall in Love", "Sail
Away", "Someone", and "Te Quiero Mia", the last of which being a re-arrangement of "I Had a Good Time", from "Corporate America".
</item 17>

<item 18>
Chasing Cars
The song was featured in the 2016 documentary Holy Hell about the 1980s West Hollywood cult Buddhafield and its allegedly manipulative and abusive leader. The
song plays on toward the end of the documentary as ex-members of the cult are seen dancing in a field and while crying. The song is referenced by Ed Sheeran in
his song ``All of the Stars ''. Grey's Anatomy Season 7, Episode 18,`` Song Beneath the Song'', featured characters singing ``Chasing Cars ''in a musical
episode.
</item 18>

<item 19>
Melbourne
Melbourne has four airports. Melbourne Airport, at Tullamarine, is the city's main international and domestic gateway and second busiest in Australia. The
airport is home base for passenger airlines Jetstar Airways and Tiger Airways Australia and cargo airlines Australian air Express and Toll Priority; and is a
major hub for Qantas and Virgin Australia. Avalon Airport, located between Melbourne and Geelong, is a secondary hub of Jetstar. It is also used as a freight
and maintenance facility. Buses and taxis are the only forms of public transport to and from the city's main airports. Air Ambulance facilities are available
for domestic and international transportation of patients. Melbourne also has a significant general aviation airport, Moorabbin Airport in the city's south east
that also handles a small number of passenger flights. Essendon Airport, which was once the city's main airport also handles passenger flights, general aviation
and some cargo flights.
</item 19>

<item 20>
Don't Stop Believin'
``Do n't Stop Believin '''was recorded by the cast of American television series, Glee. It is the first single released from the soundtrack of the series, Glee:
The Music, Volume 1 and was performed on the first episode of the initial season,`` Pilot''. A portion of the song was performed again in the episode ``The
Rhodes Not Taken ''. A second version was performed by the cast in the first season's finale episode,`` Journey to Regionals'', for the glee club's Regionals
competition; it is included in the EP soundtrack, Glee: The Music, Journey to Regionals. A third version was performed by Lea Michele as Rachel Berry in the
nineteenth episode of the fourth season of the show, ``Sweet Dreams ''; it was released as a single April 23, 2013. A fourth version was performed in the 2014
episode`` New Directions''. The Glee arrangement was adapted from Petra Haden's version. The ``Regionals Version ''earned a nomination for Grammy Award for Best
Pop Performance by a Duo or Group with Vocals for the 2011 ceremony.
</item 20>

<item 21>
Duluth Superior Symphony Orchestra
The Duluth Superior Symphony Orchestra (DSSO) is an American orchestra based in Duluth, Minnesota. Founded in 1932 as the Duluth Civic Orchestra, it became the
city's first permanent symphony orchestra. In 2000, it performed the North American premiere of "Spring Symphony" by Chinese composer Xiao-Gang Ye. Since 1966,
the DSSO has performed at the Duluth Entertainment Convention Center (DECC) Auditorium. The orchestra's season runs from September to May each year.
</item 21>

<item 22>
Legally Blonde: The Musical – The Search for Elle Woods
The winner of the show, Bailey Hanks, in addition to being cast in the role, was given the opportunity to record her own single of the musical's first - act
closer, ``So Much Better ''. The show concluded on July 21, 2008. Autumn Hurlbert was the runner up. She served as Hanks' understudy and performed in the
ensemble of the show (replacing Becky Gulsvig who left to join the tour). Bundy's last performance in the musical was on July 20, 2008. Hanks began performances
on July 23, 2008 and remained with the show until it closed on October 19, 2008.
</item 22>

<item 23>
Montclair-Boonton Line
Trains along the Montclair-Boonton Line heading eastward usually originate at Hackettstown, Mount Olive, Lake Hopatcong, Dover, or Montclair State University,
bound for either Hoboken Terminal or New York Penn Station.
</item 23>

<item 24>
Loew's Grand Theatre
Loew's Grand Theater, originally DeGive's Grand Opera House, was a movie theater at the corner of Peachtree and Forsyth Streets in downtown Atlanta, Georgia, in
the United States. It was most famous as the site of the 1939 premiere of "Gone with the Wind", which was attended by the stars of the film, except for the
African Americans who appeared in it, who were also excluded from the souvenir program. (They were to be segregated and be in the "colored-only" regions if they
were to be present in the theaters at all.)
</item 24>

<item 25>
Carried Away (band)
Carried Away was a Canadian contemporary Christian musical group from Ontario, Canada. Signed to independent record label Glide Records until 2009, the group
released three studio albums.
</item 25>

<item 26>
Finsbury Park station
The interchange consists of a National Rail station, a London Underground station and two bus stations, all interconnected. The main entrances are by the
eastern bus station on Station Place. The National Rail ticket office here lies in between one entrance marked by the Underground roundel symbol, while the
other is marked by the National Rail symbol, and provides direct access to the main line platforms. There is another exit by the western bus station along Wells
Terrace, incorporating the Underground ticket office, plus a narrow side entrance to the south on the A503 Seven Sisters Road. The complex is located in
Travelcard Zone 2.
</item 26>

<item 27>
Since You Been Gone
Rainbow's cover version, released in 1979 with Graham Bonnet on lead vocals, was a Top 10 single in the United Kingdom and was named the 82nd best hard rock
song of all time by VH1. Rainbow's version was used in a 2009 T - Mobile advertisement filmed at Liverpool Street station in London, England.
</item 27>

<item 28>
Leave (Get Out)
"Leave (Get Out)" was written by Soulshock, Kenneth Karlin, Alex Cantrell and Phillip "Whitey" White of The Trackheads, while production and arrangement was
helmed by Soulshock & Karlin. The song was recorded at Soulpower Studios and Westlake Studios in Los Angeles, California. Soulshock also mixed the song at
Soulpower Studios and provided all the instruments with Karlin. The guitars, however, were performed by Eric Jackson and Sean Hurley. "Leave (Get Out)" was
released as JoJo's debut single on February 24, 2004, through Blackground Records, via digital download and physical single. The single released in the United
States included the song and a b-side, "Not That Kinda Girl". On June 21, 2004, the song was released to European markets in CD and maxi single formats. The
song was released in the United Kingdom and Ireland on August 30, 2004 as a CD single and digital download.
</item 28>

<item 29>
Soul Train
Soul Train was an American music - dance television program which aired in syndication from October 2, 1971 to March 25, 2006. In its 35 - year history, the
show primarily featured performances by R&B, soul, dance / pop and hip hop artists, although funk, jazz, disco and gospel artists also appeared. The series was
created by Don Cornelius, who also served as its first host and executive producer.
</item 29>

<item 30>
Toronto Coach Terminal
The Toronto Coach Terminal is the central bus station for inter-city services in Toronto, Ontario, Canada. It is located at 610 Bay Street, in the city's
Downtown. The terminal is owned by Toronto Coach Terminal Inc., a wholly owned subsidiary of the Toronto Transit Commission (TTC). The TTC managed the station
directly until July 8, 2012, when it was leased out in its entirety to bus lines Coach Canada and Greyhound Canada for $1.2 million annually. Opened in 1931 as
the Gray Coach Terminal, the Art Deco style terminal was home base for Gray Coach, an interurban bus service then owned by the TTC. It replaced an earlier open
air terminal, Gray Line Terminal.
</item 30>

<item 31>
Walk on the Wild Side (Lou Reed song)
The lyrics, describing a series of individuals and their journeys to New York City, refer to several of the regular ``superstars ''at Andy Warhol's New York
studio, the Factory, namely Holly Woodlawn, Candy Darling, Joe Dallesandro, Jackie Curtis and Joe Campbell (referred to in the song by his nickname Sugar Plum
Fairy). Candy Darling was also the subject of Reed's earlier song for The Velvet Underground,`` Candy Says''.
</item 31>

<item 32>
The Spirit of Notre Dame
The Spirit of Notre Dame is a 1931 American drama film directed by Russell Mack, written by Walter DeLeon, Robert Keith, Richard Schayer and Dale Van Every, and
starring Lew Ayres, Sally Blane, William Bakewell, Andy Devine, Harry Barris and J. Farrell MacDonald. It was released on October 13, 1931, by Universal
Pictures.
</item 32>

<item 33>
Hall of Great Western Performers
The Hall of Great Western Performers is a Hall of Fame at the National Cowboy & Western Heritage Museum in Oklahoma City, Oklahoma, United States. It is
sometimes referred to as the "Western Performers Hall of Fame". It is a presentation that explores the various ways the west has been interpreted in literature
and film.
</item 33>

<item 34>
Scott Gross
Scott Gross is an American musician, guitarist, composer, producer, audio engineer and writer known as a member of the band From Autumn To Ashes and owner and
founder of Hit And Run Studios in Long Island, New York. Before From Autumn To Ashes he was in a local band called Who's To Blame with Francis Mark. Gross was
one of the songwriters in From Autumn To Ashes and also wrote lyrics for the first two albums along with Perri and Mark.
</item 34>

<item 35>
End of the Line (Traveling Wilburys song)
``End of the Line ''is the last track from the Traveling Wilburys' first album, Volume 1, released in 1988. It was also issued as the band's second single, in
January 1989. The song's riding - on - the - rails rhythm suggests its theme and the on - the - move nature of the group. It features all the Wilburys
(excluding Bob Dylan, who was on tour at the time) as lead singers; George Harrison, Jeff Lynne and Roy Orbison sing the choruses in turn, while Tom Petty sings
the verses. The song was mainly written by Harrison and was assigned to his publishing company. In keeping with the collaborative concept behind the Wilburys
project, however, all five members received a songwriting credit.
</item 35>

<item 36>
The Philadelphia Brass
The Philadelphia Brass is a touring professional brass quintet based in Philadelphia, Pennsylvania. Noted and acclaimed for its members' excellent musicianship
and humorous dispositions, The Philadelphia Brass has performed in over 500 concerts, toured internationally as well as throughout the United States of America,
and given numerous clinics and master classes. In addition to its status as a performing ensemble, The Philadelphia Brass is committed to public education; the
group has coached musicians of all ages, and each member is a noted music educator.
</item 36>

<item 37>
Riding into the Sunset
Riding into the Sunset is a bronze sculpture by Electra Waggoner Biggs, depicting Will Rogers on his horse, Soapsuds. There are four castings, located in Fort
Worth, Texas, Claremore, Oklahoma, Lubbock, Texas, and Dallas, Texas.
</item 37>

<item 38>
Exit 57
Exit 57 is a 30-minute sketch comedy series that aired on the American television channel Comedy Central from 1995 to 1996; its cast was composed of comedians
Amy Sedaris, Paul Dinello, Stephen Colbert, Jodi Lennon, and Mitch Rouse, all of whom had previously studied improv at The Second City in Chicago. In 1999
Sedaris, Dinello, Colbert and Rouse would also create the Comedy Central show "Strangers with Candy".
</item 38>

<item 39>
Richmond, Virginia
The Richmond area also has two railroad stations served by Amtrak. Each station receives regular service from north of Richmond including Washington, D.C.,
Philadelphia, and New York. The suburban Staples Mill Road Station is located on a major north-south freight line and receives all service to and from all
points south including, Raleigh, Durham, Savannah, Newport News, Williamsburg and Florida. Richmond's only railway station located within the city limits, the
historic Main Street Station, was renovated in 2004. As of 2010, the station only receives trains headed to and from Newport News and Williamsburg due to track
layout. As a result, the Staples Mill Road station receives more trains and serves more passengers overall.
</item 39>

<item 40>
Teri Byrne
Byrne grew up in Atlanta and spent a lot of time in the stables in which her father raised Arabian horses. She devoted much of her time to speaking out against
cruelty to animals and the inhumane treatment of greyhounds and saddlebred horses. Byrne later graduated from Arizona State University with Honors in
Communication.
</item 40>

<item 41>
Grease (film)
The opening beach scene was shot at Malibu's Leo Carrillo State Beach, making explicit reference to From Here to Eternity. The exterior Rydell scenes, including
the basketball, baseball and track segments, were shot at Venice High School in Venice, California, while the Rydell interiors, including the high school dance,
were filmed at Huntington Park High School. The sleepover was shot at a private house in East Hollywood. The Paramount Pictures studio lot was the location of
the scenes that involve Frosty Palace and the musical numbers ``Greased Lightning ''and`` Beauty School Dropout''. The drive - in movie scenes were shot at the
Burbank Pickwick Drive - In (it was closed and torn down in 1989 and a shopping center took its place). The race was filmed at the Los Angeles River, between
the First and Seventh Street Bridges, where many other films have been shot. The final scene where the carnival took place used John Marshall High School. And
due to budget cuts a short scene was filmed at Hazard Park in Los Angeles.
</item 41>

<item 42>
Billy Goat Tavern
The first location, at 1855 W. Madison St., was opened in 1934 when William ``Billy Goat ''Sianis bought the Lincoln Tavern, near Chicago Stadium, for $205 with
a bounced check (he made good on it with the proceeds from the first weekend they were open). When the 1944 Republican National Convention came to town, he
posted a sign saying`` No Republicans allowed,'' causing the place to be packed with Republicans demanding to be served. Of course, a great deal of publicity
followed, which Sianis characteristically took advantage of.
</item 42>

<item 43>
New York City
New York City's public bus fleet is the largest in North America, and the Port Authority Bus Terminal, the main intercity bus terminal of the city, serves 7,000
buses and 200,000 commuters daily, making it the busiest bus station in the world.
</item 43>

<item 44>
Peace Center
The Peace Center is a performing arts center located in Greenville, South Carolina. It is composed of a concert hall, theater, and amphitheatre. It is located
adjacent to Falls Park. It hosts over 300 events each year, including classical music, Broadway shows, and appearances by popular artists such as David
Copperfield.
</item 44>

<item 45>
Lake Ray Hubbard Transit Center
Lake Ray Hubbard Transit Center is a small bus-only station located on Duck Creek Dr. west of Broadway (Belt Line Rd.) in Garland, Texas (U.S.A.). It is owned
and operated by Dallas Area Rapid Transit, whose buses mostly serve Lake Ray Hubbard as well as South Garland Transit Center and Downtown Garland Station
</item 45>

<item 46>
Richmond, Virginia
From earliest days, Virginia, and Richmond in particular, have welcomed live theatrical performances. From Lewis Hallam's early productions of Shakespeare in
Williamsburg, the focus shifted to Richmond's antebellum prominence as a main colonial and early 19th century performance venue for such celebrated American and
English actors as William Macready, Edwin Forrest, and the Booth family. In the 20th century, Richmonders' love of theater continued with many amateur troupes
and regular touring professional productions. In the 1960s a small renaissance or golden age accompanied the growth of professional dinner theaters and the
fostering of theater by the Virginia Museum, reaching a peak in the 1970s with the establishment of a resident Equity company at the Virginia Museum Theater
(now the Leslie Cheek) and the birth of Theatre IV, a company that continues to this day.
</item 46>

<item 47>
Gillette Stadium
Gillette Stadium is a stadium located in Foxborough, Massachusetts, 28 miles (45 km) southwest of downtown Boston and 20 miles (32 km) northeast of downtown
Providence, Rhode Island. It serves as the home stadium and administrative offices for both the NFL's New England Patriots football franchise and MLS's New
England Revolution soccer team. In 2012, it also became the home stadium for the football program of the University of Massachusetts (UMass), while on - campus
Warren McGuirk Alumni Stadium was undergoing renovations. Gillette will continue to host higher attended home games.
</item 47>

<item 48>
PD-4501 Scenicruiser
The GMC PD-4501 Scenicruiser, manufactured by General Motors for The Greyhound Corporation, was a three-axle monocoque two-level coach used by Greyhound from
July 1954 into the mid-70's. 1,001 were made between 1954 and 1956.
</item 48>

<item 49>
Hyundai Aero City
The Hyundai Aero City (hangul:현대 에어로시티) is a heavy-duty single-decker bus built by Hyundai Motor Company and primarily used as a city bus and a intercity bus as
either a complete bus or a bus chassis. It is distinguishable by a front 'Aero City' badge, but the common Hyundai badge is usually on the rear. The model's
principal competitors is the Daewoo BS/BM bus series, but it also competed against the now-discontinued Kia AM bus series (originally Asia AM).
</item 49>

<item 50>
Bowling Green Ballpark
Bowling Green Ballpark was designed by architectural firm DLR Group. The outfield wall in Bowling Green Ballpark is unique in that it is concave in right-center
because of the shape of a pre-existing road behind the field. The large video board in right-center includes a 16-foot by 32-foot video screen. Embedded in the
left field wall is a 6-foot by 68-foot LED display board, behind which is a picnic area. There are two grass lawn seating areas- one in left-center and one at
the right field line. The kids play area boasts an inflatable customized with the Hot Rods' logo, a carousel, and a playground. The Reinhart Club is a bar
located on suite level directly behind home plate. Also on the suite level are 10 suites, the Hall of Fame suite, and a party deck, The Coca-Cola Deck.
</item 50>
=== END ITEM id=eb331133214141c8 ===

=== ITEM id=07cc346a7511a4af ===
Gold sentences and facts:
Sentence 0: The Daily News, originally the Palo Alto Daily News, is a free newspaper owned by MediaNews Group and located in Menlo Park. It was formerly published seven days a week and at one point had a circulation of 67,000 (a figure that included five zoned editions which no longer exist). The "Daily News" is distributed in red newspaper racks and in stores, coffee shops, restaurants, schools and major workplaces. As of April 7, 2009 the paper ceased to be published as "The Palo Alto Daily News" and was consolidated with other San Francisco Peninsula "Daily News" titles; it published five days a week, Tuesday through Saturday. Weekday editions were delivered to selected homes. While continuing to publish daily online, "The Daily News" cut its print edition back to three days a week in 2013, and one day a week in 2015.
  Fact 0.0: The Daily News, originally the Palo Alto Daily News, is a free newspaper owned by MediaNews Group and located in Menlo Park.
  Fact 0.1: The Daily News was formerly published seven days a week.
  Fact 0.2: The Daily News at one point had a circulation of 67,000.
  Fact 0.3: The 67,000 circulation figure included five zoned editions which no longer exist.
  Fact 0.4: The Daily News is distributed in red newspaper racks and in stores, coffee shops, restaurants, schools and major workplaces.
  Fact 0.5: As of April 7, 2009, the paper ceased to be published as 'The Palo Alto Daily News'.
  Fact 0.6: As of April 7, 2009, the paper was consolidated with other San Francisco Peninsula 'Daily News' titles.
  Fact 0.7: After April 7, 2009, the paper published five days a week, Tuesday through Saturday.
  Fact 0.8: Weekday editions of the paper were delivered to selected homes.
  Fact 0.9: The Daily News continued to publish daily online.
  Fact 0.10: The Daily News cut its print edition back to three days a week in 2013.
  Fact 0.11: The Daily News cut its print edition back to one day a week in 2015.
Sentence 1: In December, 2013, the Herald's parent company Media News Group merged to become Digital First Media. In the year to come, the paper underwent a "reorganization plan" which included a redesign of both the newspaper and website, the move of newspaper production out-of-area, as well as a change in editor.
  Fact 1.0: In December 2013, the Herald's parent company Media News Group merged to become Digital First Media.
  Fact 1.1: In the year after December 2013, the Herald underwent a 'reorganization plan'.
  Fact 1.2: The Herald's reorganization plan included a redesign of both the newspaper and website.
  Fact 1.3: The Herald's reorganization plan included the move of newspaper production out-of-area.
  Fact 1.4: The Herald's reorganization plan included a change in editor.

Retrieved items:
<item 1>
Haarlems Dagblad
The Haarlems Dagblad is a regional newspaper in Haarlem, Netherlands. It makes claim to being the newspaper with the oldest publishing history in the world,
even if this claim is based on its (forced) merger with another title.
</item 1>

<item 2>
Le Parisien
Le Parisien (; French for "The Parisian") is a French daily newspaper covering both international and national news, and local news of Paris and its suburbs. It
is owned by LVMH Moët Hennessy Louis Vuitton SE, better known as LVMH.
</item 2>

<item 3>
Daily Reporter (Greenfield, Indiana)
The Daily Reporter is an American daily newspaper published Mondays through Saturdays in Greenfield, Indiana. It is owned by Home News Enterprises.
</item 3>

<item 4>
Richmond, Virginia
The Richmond Times-Dispatch, the local daily newspaper in Richmond with a Sunday circulation of 120,000, is owned by BH Media, a subsidiary of Warren Buffett's
Berkshire Hathaway company. Style Weekly is a standard weekly publication covering popular culture, arts, and entertainment, owned by Landmark Communications.
RVA Magazine is the city's only independent art music and culture publication, was once monthly, but is now issued quarterly. The Richmond Free Press and the
Voice cover the news from an African-American perspective.
</item 4>

<item 5>
Vancouver Courier
The Vancouver Courier is a Canadian semiweekly local newspaper published in Vancouver, British Columbia, by the Van-Net chain owned by Glacier Media Group.
Currently, it is Canada's largest distributed community newspaper, with a weekly distribution of 265,000. The circulation estimate includes The "Vancouver
Courier", The "Vancouver Courier Downtown", and the "Vancouver Courier Westside", and The "Vancouver Courier Eastside" on Wednesdays.
</item 5>

<item 6>
Inland Valley Daily Bulletin
Donrey Media formed the paper in 1990 by merging the "Progress Bulletin" of Pomona with "The Daily Report" of Ontario. Donrey had owned both papers since 1967.
It is now owned by Digital First Media, who took control of the paper from Donrey in 1999.
</item 6>

<item 7>
Ann Arbor, Michigan
The Ann Arbor News, owned by the Michigan-based Booth Newspapers chain, is the major daily newspaper serving Ann Arbor and the rest of Washtenaw County. The
newspaper ended its 174-year print run in 2009, due to economic difficulties. It was replaced by AnnArbor.com, but returned to a limited print publication under
its former name in 2013. Another Ann Arbor-based publication that has ceased production was the Ann Arbor Paper, a free monthly. Ann Arbor has been said to be
the first significant city to lose its only daily paper. The Ann Arbor Chronicle, an online newspaper, covered local news, including meetings of the library
board, county commission, and DDA until September 3, 2014.
</item 7>

<item 8>
The Washington Post
The Washington Post is an American daily newspaper founded on December 6, 1877. It is the largest newspaper published in Washington, D.C., the capital city of
the United States, and has a particular emphasis on national politics. Its slogan is ``Democracy Dies in Darkness. ''Daily broadsheet editions are printed for
the District of Columbia, Maryland, and Virginia.
</item 8>

<item 9>
The Monterey County Herald
In December, 2013, the Herald's parent company Media News Group merged to become Digital First Media. In the year to come, the paper underwent a "reorganization
plan" which included a redesign of both the newspaper and website, the move of newspaper production out-of-area, as well as a change in editor.
</item 9>

<item 10>
Politics Daily
Politics Daily was an American political journalism web site launched by AOL News in April 2009. It described itself as a "political news magazine for the
general reader."
</item 10>

<item 11>
MSNBC
MSNBC is an American news cable and satellite television network that provides news coverage and political commentary from NBC News on current events. MSNBC is
owned by the NBCUniversal News Group, a unit of the NBCUniversal Television Group division of NBCUniversal (all of which are ultimately owned by Comcast). MSNBC
and its website were founded in 1996 under a partnership between Microsoft and General Electric's NBC unit, hence the network's naming. Although they had the
same name, msnbc.com and MSNBC maintained separate corporate structures and news operations. msnbc.com was headquartered on the Microsoft campus in Redmond,
Washington while MSNBC operated out of NBC's headquarters in New York City. Microsoft divested its stakes in the MSNBC channel in 2005 and in msnbc.com in July
2012. The general news site was rebranded as NBCNews.com, and a new msnbc.com was created as the online home of the cable channel.
</item 11>

<item 12>
The Daily News (Palo Alto)
The Daily News, originally the Palo Alto Daily News, is a free newspaper owned by MediaNews Group and located in Menlo Park. It was formerly published seven
days a week and at one point had a circulation of 67,000 (a figure that included five zoned editions which no longer exist). The "Daily News" is distributed in
red newspaper racks and in stores, coffee shops, restaurants, schools and major workplaces. As of April 7, 2009 the paper ceased to be published as "The Palo
Alto Daily News" and was consolidated with other San Francisco Peninsula "Daily News" titles; it published five days a week, Tuesday through Saturday. Weekday
editions were delivered to selected homes. While continuing to publish daily online, "The Daily News" cut its print edition back to three days a week in 2013,
and one day a week in 2015.
</item 12>

<item 13>
Dominion Enterprises
Dominion Enterprises is a Norfolk, Virginia-based media and information services company for the automotive, real estate, and travel industries. It has Internet
and printed media operations. Dominion Enterprises was established in September 2006 by Landmark Media Enterprises (formerly Landmark Communications), following
a division of assets of its predecessor company, Trader Publishing, between shared owners Landmark and Cox Enterprises. In September 2017, Dominion Enterprises
sold ForRent.com to CoStar Group for $350 million in cash and $35 million worth of stock. In May 2017, Dominion Domains, division of Dominion Enterprises,
launched new website servicing the domain name industry.
</item 13>

<item 14>
Le Dauphiné libéré
Le Dauphiné libéré is a provincial daily French newspaper known for its emphasis on local news and events. The paper is published in Grenoble, France.
</item 14>

<item 15>
The Herald-Press (Harvey, North Dakota)
The Herald-Press is a weekly newspaper published in Harvey, North Dakota in the United States. It was founded in 1985 by Charles Eldredge, who merged the
"Harvey Herald" with the "Wells County Free Press" of Fessenden. Eldredge retired in 2001. The paper's circulation is around 2,100.
</item 15>

<item 16>
Le Soir
Le Soir (, "The Evening") is a French-language daily Belgian newspaper. Founded in 1887 by Emile Rossel, it was intended as a politically-independent and
traditionally Liberal source of news. It is one of the most popular Francophone newspapers in Belgium, competing with "La Libre Belgique", and since 2005 has
appeared in Berliner format. It is owned by Rossel & Cie, which also owns several Belgian news outlets and the French paper "La Voix du Nord".
</item 16>

<item 17>
Sunday Mercury (New York)
The Sunday Mercury (1839–1896) (sometimes referred to as the New York Sunday Mercury) was a weekly Sunday newspaper published in New York City that grew to
become the highest-circulation weekly newspaper (at least by its own claims) in the United States at its peak. It was known for publishing and popularizing the
work of many notable 19th-century writers, including Charles Farrar Browne and Robert Henry Newell, and was the first Eastern paper to publish Mark Twain. It
was also the first newspaper to provide regular coverage of baseball, and was popular for the extensive war correspondence from soldiers it published during the
Civil War.
</item 17>

<item 18>
The Sun (United Kingdom)
Murdoch has responded to some of the arguments against the newspaper by saying that critics are "snobs" who want to "impose their tastes on everyone else",
while MacKenzie claims the same critics are people who, if they ever had a "popular idea", would have to "go and lie down in a dark room for half an hour". Both
have pointed to the huge commercial success of the Sun in this period and its establishment as Britain's top-selling newspaper, claiming that they are "giving
the public what they want". This conclusion is disputed by critics. John Pilger has said that a late-1970s edition of the Daily Mirror, which replaced the usual
celebrity and domestic political news items with an entire issue devoted to his own front-line reporting of the genocide in Pol Pot's Cambodia, not only outsold
The Sun on the day it was issued but became the only edition of the Daily Mirror to ever sell every single copy issued throughout the country, something never
achieved by The Sun.
</item 18>

<item 19>
Nieuwsblad van het Noorden
The Nieuwsblad van het Noorden (; "Newspaper of the North") is a former regional daily newspaper from the city of Groningen in the Netherlands. It was published
from 1888 to 2002, when it was merged with the "Groninger Dagblad" and the "Drentse Courant" into the "Dagblad van het Noorden", which published its first
edition on 2 April 2002.
</item 19>

<item 20>
Kyunghyang Shinmun
The Kyunghyang Shinmun or Kyonghyang Sinmun is a major daily newspaper published in South Korea. It is based in Seoul. The name literally means "Urbi et Orbi
Daily News".
</item 20>
=== END ITEM id=07cc346a7511a4af ===
