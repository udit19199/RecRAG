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

=== ITEM id=c141b1d6672fb2f9 ===
Gold sentences and facts:
Sentence 0: After the construction was complete there was no further room for expansion at Les Corts. Back-to-back La Liga titles in 1948 and 1949 and the signing of László Kubala in June 1950, who would later go on to score 196 goals in 256 matches, drew larger crowds to the games. The club began to make plans for a new stadium. The building of Camp Nou commenced on 28 March 1954, before a crowd of 60,000 Barça fans. The first stone of the future stadium was laid in place under the auspices of Governor Felipe Acedo Colunga and with the blessing of Archbishop of Barcelona Gregorio Modrego. Construction took three years and ended on 24 September 1957 with a final cost of 288 million pesetas, 336% over budget.
  Fact 0.0: After the construction was complete, there was no further room for expansion at Les Corts.
  Fact 0.1: Back-to-back La Liga titles in 1948 and 1949 drew larger crowds to the games.
  Fact 0.2: The signing of László Kubala in June 1950 drew larger crowds to the games.
  Fact 0.3: László Kubala would later go on to score 196 goals in 256 matches.
  Fact 0.4: The club began to make plans for a new stadium.
  Fact 0.5: The building of Camp Nou commenced on 28 March 1954, before a crowd of 60,000 Barça fans.
  Fact 0.6: The first stone of the future stadium was laid in place under the auspices of Governor Felipe Acedo Colunga.
  Fact 0.7: The first stone of the future stadium was laid with the blessing of Archbishop of Barcelona Gregorio Modrego.
  Fact 0.8: Construction of Camp Nou took three years.
  Fact 0.9: Construction of Camp Nou ended on 24 September 1957.
  Fact 0.10: Camp Nou had a final cost of 288 million pesetas.
  Fact 0.11: The final cost of Camp Nou was 336% over budget.
Sentence 1: The competition format follows the usual double round - robin format. During the course of a season, which lasts from August to May, each club plays every other club twice, once at home and once away, for 38 matchdays. Teams receive three points for a win, one point for a draw, and no points for a loss. Teams are ranked by total points, with the highest - ranked club at the end of the season crowned champion.
  Fact 1.0: The competition format follows the usual double round-robin format.
  Fact 1.1: A season lasts from August to May.
  Fact 1.2: During a season, each club plays every other club twice, once at home and once away.
  Fact 1.3: A season consists of 38 matchdays.
  Fact 1.4: Teams receive three points for a win.
  Fact 1.5: Teams receive one point for a draw.
  Fact 1.6: Teams receive no points for a loss.
  Fact 1.7: Teams are ranked by total points.
  Fact 1.8: The highest-ranked club at the end of the season is crowned champion.

Retrieved items:
<item 1>
La Liga
A total of 62 teams have competed in La Liga since its inception. Nine teams have been crowned champions, with Real Madrid winning the title a record 33 times
and Barcelona 24 times. After Athletic Bilbao claimed several titles in the league's early years, Real Madrid dominated the championship from the 1950s through
to the 1980s, when Athletic and neighbours Real Sociedad each won the league twice. From the 1990s onwards, Barcelona (14 titles) and Real Madrid (9 titles)
were both prominent, though La Liga also saw other champions, including Atlético Madrid, Valencia, and Deportivo de La Coruña. In the 2010s, Atlético Madrid
became increasingly strong, forming a trio alongside Real Madrid and Barcelona which occupied the podium places exclusively.
</item 1>

<item 2>
FC Barcelona
In the 2005–06 season, Barcelona repeated their league and Supercup successes. The pinnacle of the league season arrived at the Santiago Bernabéu Stadium in a
3–0 win over Real Madrid. It was Frank Rijkaard's second victory at the Bernabéu, making him the first Barcelona manager to win there twice. Ronaldinho's
performance was so impressive that after his second goal, which was Barcelona's third, some Real Madrid fans gave him a standing ovation. In the Champions
League, Barcelona beat the English club Arsenal in the final. Trailing 1–0 to a 10-man Arsenal and with less than 15 minutes remaining, they came back to win
2–1, with substitute Henrik Larsson, in his final appearance for the club, setting up goals for Samuel Eto'o and fellow substitute Juliano Belletti, for the
club's first European Cup victory in 14 years.
</item 2>

<item 3>
El Clásico
El Clásico Team kits Locale Spain Teams Barcelona Real Madrid Latest meeting Real Madrid 2 -- 0 Barcelona Supercopa de España (16 August 2017) Next meeting Real
Madrid v Barcelona La Liga (23 December 2017) Stadiums Camp Nou (Barcelona) Santiago Bernabéu (Real Madrid) Statistics Meetings total Competitive matches: 235
Exhibition matches: 34 Total matches: 269 Most wins Competitive matches: Real Madrid (95) Exhibition matches: Barcelona (20) Total matches: Barcelona (111) Most
player appearances Manolo Sanchís (43) Top scorer Lionel Messi (25) Largest victory Real Madrid 11 -- 1 Barcelona Copa del Rey (19 June 1943)
</item 3>

<item 4>
FC Barcelona
In 2010, Forbes evaluated Barcelona's worth to be around €752 million (USD $1 billion), ranking them fourth after Manchester United, Real Madrid, and Arsenal,
based on figures from the 2008–09 season. According to Deloitte, Barcelona had a recorded revenue of €366 million in the same period, ranking second to Real
Madrid, who generated €401 million in revenue. In 2013, Forbes magazine ranked Barcelona the third most valuable sports team in the world, behind Real Madrid
and Manchester United, with a value of $2.6 billion. In 2014, Forbes ranked them the second most valuable sports team in the world, worth $3.2 billion, and
Deloitte ranked them the world's fourth richest football club in terms of revenue, with an annual turnover of €484.6 million.
</item 4>

<item 5>
La Liga
The competition format follows the usual double round - robin format. During the course of a season, which lasts from August to May, each club plays every other
club twice, once at home and once away, for 38 matchdays. Teams receive three points for a win, one point for a draw, and no points for a loss. Teams are ranked
by total points, with the highest - ranked club at the end of the season crowned champion.
</item 5>

<item 6>
List of UEFA club competition winners
Real Madrid hold the record for the most overall titles, with 22 followed by Milan's 17 titles. Spanish teams hold the record for the most wins in each of the
three main UEFA club competitions: Real Madrid, with thirteen European Cup / UEFA Champions League titles; Sevilla, with five UEFA Cup / UEFA Europa League
titles; and Barcelona, with four Cup Winners' Cup titles. Milan share the most Super Cup wins (five) with Barcelona, and the most Intercontinental Cup wins
(three) with Real Madrid. German clubs Hamburg, Schalke 04 and Stuttgart, and Spanish club Villarreal are the record holders by titles won in the UEFA Intertoto
Cup (twice each).
</item 6>

<item 7>
El Clásico
El Clásico Team kits -- Real Madrid in white, Barcelona in blue and red Locale Spain Teams Barcelona Real Madrid Latest meeting Barcelona 5 -- 1 Real Madrid La
Liga (28 October 2018) Next meeting Real Madrid v. Barcelona La Liga (3 March 2019) Stadiums Camp Nou (Barcelona) Santiago Bernabéu (Real Madrid) Statistics
Meetings total Competitive matches: 238 Exhibition matches: 34 Total matches: 272 Most wins Competitive matches: Real Madrid (95) Exhibition matches: Barcelona
(20) Total matches: Barcelona (113) Most player appearances Manolo Sanchís (43) Top scorer Lionel Messi (26) Largest victory Real Madrid 11 -- 1 Barcelona Copa
del Rey (19 June 1943)
</item 7>

<item 8>
Premier League
Between the 1992–93 season and the 2012–13 season, Premier League clubs had won the UEFA Champions League four times (as well as supplying five of the
runners-up), behind Spain's La Liga with six wins, and Italy's Serie A with five wins, and ahead of, among others, Germany's Bundesliga with three wins (see
table here). The FIFA Club World Cup (or the FIFA Club World Championship, as it was originally called) has been won by Premier league clubs once (Manchester
United in 2008), and they have also been runners-up twice, behind Brazil's Brasileirão with four wins, and Spain's La Liga and Italy's Serie A with two wins
each (see table here).
</item 8>

<item 9>
A.C. Milan
A.C. Milan honours Type Competition Titles Seasons / Years Domestic Serie A 18 1901, 1906, 1907, 1950 -- 51, 1954 -- 55, 1956 -- 57, 1958 -- 59, 1961 -- 62,
1967 -- 68, 1978 -- 79, 1987 -- 88, 1991 -- 92, 1992 -- 93, 1993 -- 94, 1995 -- 96, 1998 -- 99, 2003 -- 04, 2010 -- 11 Serie B 1980 -- 81, 1982 -- 83 Coppa
Italia 5 1966 -- 67, 1971 -- 72, 1972 -- 73, 1976 -- 77, 2002 -- 03 Supercoppa Italiana 7 1988, 1992, 1993, 1994, 2004, 2011, 2016 Continent European Cup / UEFA
Champions League 7 1962 -- 63, 1968 -- 69,
</item 9>

<item 10>
FC Barcelona
Barcelona Full name Futbol Club Barcelona Nickname (s) Barça or Blaugrana (team) Culés or Barcelonistas (supporters) Blaugranes or Azulgranas (supporters) Short
name FCB Founded 29 November 1899; 117 years ago (1899 - 11 - 29) as Foot - Ball Club Barcelona Ground Camp Nou Ground Capacity 99,354 President Josep Maria
Bartomeu Coach Ernesto Valverde League La Liga 2016 -- 17 La Liga, 2nd Website Club website Home colours Away colours Third colours Current season
</item 10>

<item 11>
El Clásico
The rivalry reflected in El Clásico matches comes about as Real Madrid and Barcelona are the most successful football clubs in Spain. As seen below, Barcelona
leads Real Madrid 94 -- 91 in terms of official overall trophies. While the Inter-Cities Fairs Cup is recognised as the predecessor to the UEFA Cup, it was not
organised by UEFA. Consequently, UEFA does not consider clubs' records in the Fairs Cup to be part of their European record. However, FIFA does view the
competition as a major honour.
</item 11>

<item 12>
A.C. Milan
1968 -- 69, 1988 -- 89, 1989 -- 90, 1993 -- 94, 2002 -- 03, 2006 -- 07 UEFA Cup Winners' Cup 1967 -- 68, 1972 -- 73 UEFA Super Cup 5 1989, 1990, 1994, 2003,
2007 Worldwide Intercontinental Cup 1969, 1989, 1990 FIFA Club World Cup 2007
</item 12>

<item 13>
FC Barcelona
There is often a fierce rivalry between the two strongest teams in a national league, and this is particularly the case in La Liga, where the game between
Barcelona and Real Madrid is known as El Clásico. From the start of national competitions the clubs were seen as representatives of two rival regions in Spain:
Catalonia and Castile, as well as of the two cities. The rivalry reflects what many regard as the political and cultural tensions felt between Catalans and the
Castilians, seen by one author as a re-enactment of the Spanish Civil War.
</item 13>

<item 14>
La Liga
The competition format follows the usual double round - robin format. During the course of a season, which lasts from August to May, each club plays every other
club twice, once at home and once away, for a total of 38 matchdays. Teams receive three points for a win, one point for a draw, and no points for a loss. Teams
are ranked by total points, with the highest - ranked club at the end of the season crowned champion.
</item 14>

<item 15>
El Clásico
Real Madrid leads the head to head results in competitive matches with 95 wins to Barcelona's 91, while Barcelona leads in total matches with 111 wins to Real
Madrid's 99. Along with Athletic Bilbao, they are the only clubs in La Liga to have never been relegated.
</item 15>

<item 16>
La Liga
A total of 62 teams have competed in La Liga since its inception. Nine teams have been crowned champions, with Real Madrid winning the title a record 33 times
and Barcelona 25 times. After Athletic Bilbao claimed several titles in the league's early years, Real Madrid dominated the championship from the 1950s through
to the 1980s, when Athletic and neighbours Real Sociedad each won the league twice. From the 1990s onwards, Barcelona (15 titles) and Real Madrid (9 titles)
were both prominent, though La Liga also saw other champions, including Atlético Madrid, Valencia, and Deportivo de La Coruña. In the 2010s, Atlético Madrid
became increasingly strong, forming a trio alongside Real Madrid and Barcelona which occupied the podium places exclusively.
</item 16>

<item 17>
FC Barcelona
After the construction was complete there was no further room for expansion at Les Corts. Back-to-back La Liga titles in 1948 and 1949 and the signing of László
Kubala in June 1950, who would later go on to score 196 goals in 256 matches, drew larger crowds to the games. The club began to make plans for a new stadium.
The building of Camp Nou commenced on 28 March 1954, before a crowd of 60,000 Barça fans. The first stone of the future stadium was laid in place under the
auspices of Governor Felipe Acedo Colunga and with the blessing of Archbishop of Barcelona Gregorio Modrego. Construction took three years and ended on 24
September 1957 with a final cost of 288 million pesetas, 336% over budget.
</item 17>

<item 18>
FC Barcelona
Barcelona is one of three founding members of the Primera División that have never been relegated from the top division, along with Athletic Bilbao and Real
Madrid. In 2009, Barcelona became the first Spanish club to win the continental treble consisting of La Liga, Copa del Rey, and the UEFA Champions League, and
also became the first football club to win six out of six competitions in a single year, completing the sextuple in also winning the Spanish Super Cup, UEFA
Super Cup and FIFA Club World Cup. In 2011, the club became European champions again and won five trophies. This Barcelona team, which reached a record six
consecutive Champions League semi-finals and won 14 trophies in just four years under Pep Guardiola, is considered by some in the sport to be the greatest team
of all time. In June 2015, Barcelona became the first European club in history to achieve the continental treble twice.
</item 18>

<item 19>
FC Barcelona
On 4 January 2016, Barcelona's transfer ban ended. The same day, they registered 77 players across all categories and ages, and both last summer signings Arda
Turan and Aleix Vidal became eligible to play with the first team. On 10 February, qualifying for the sixth Copa del Rey final in the last eight seasons, Luis
Enrique’s Barcelona broke the club's record of 28 consecutive games unbeaten in all competitions set by Guardiola’s team in the 2010–11 season, with a 1–1 draw
with Valencia in the second leg of the 2015–16 Copa del Rey.
</item 19>

<item 20>
FC Barcelona
Barcelona won the treble in the 2014–2015 season, winning La Liga, Copa del Rey and UEFA Champions League titles, and became the first European team to have won
the treble twice. On 17 May, the club clinched their 23rd La Liga title after defeating Atlético Madrid. This was Barcelona's seventh La Liga title in the last
ten years. On 30 May, the club defeated Athletic Bilbao in the Copa del Rey final at Camp Nou. On 6 June, Barcelona won the UEFA Champions League final with a
3–1 win against Juventus, which completed the treble, the club's second in 6 years. Barcelona's attacking trio of Messi, Suárez and Neymar, dubbed MSN, scored
122 goals in all competitions, the most in a season for an attacking trio in Spanish football history.
</item 20>
=== END ITEM id=c141b1d6672fb2f9 ===

=== ITEM id=706c017d9d8d38de ===
Gold sentences and facts:
Sentence 0: Wilson Phillips is an American vocal group consisting of Carnie Wilson, Wendy Wilson, and Chynna Phillips, the daughters, respectively, of Brian Wilson of The Beach Boys and of John and Michelle Phillips of The Mamas & the Papas.
  Fact 0.0: Wilson Phillips is an American vocal group.
  Fact 0.1: Wilson Phillips consists of Carnie Wilson, Wendy Wilson, and Chynna Phillips.
  Fact 0.2: Carnie Wilson and Wendy Wilson are daughters of Brian Wilson of The Beach Boys.
  Fact 0.3: Chynna Phillips is a daughter of John and Michelle Phillips of The Mamas & the Papas.
Sentence 1: Victim of Romance is singer and songwriter Michelle Phillips' first and only solo album, and was released in February 1977 (see 1977 in music). The record was unsuccessful and Phillips (previously with The Mamas & the Papas) then favored her acting career. The front cover photography was by Terry O'Neill.
  Fact 1.0: Victim of Romance is the first and only solo album of singer and songwriter Michelle Phillips.
  Fact 1.1: Victim of Romance was released in February 1977.
  Fact 1.2: Victim of Romance was unsuccessful.
  Fact 1.3: Michelle Phillips favored her acting career after Victim of Romance.
  Fact 1.4: Michelle Phillips was previously with The Mamas & the Papas.
  Fact 1.5: The front cover photography of Victim of Romance was by Terry O'Neill.

Retrieved items:
<item 1>
Who's the Boss?
By the fall of 1990, with Samantha beginning college and Jonathan in high school, Who's the Boss?, like other series getting on in years, added a new younger
cast member. Producers brought in five - year - old Billy (Jonathan Halyalkar), a kid from the Micellis' old Brooklyn neighborhood, whose grandmother left Billy
in Tony's care. He moved in with the Bower family in season 7. Billy was a comic foil to Tony, but also attempted to get into the mix in other characters'
storylines. He only lasted that season, however. In the E! True Hollywood Story about the series, Katherine Helmond remarked that Halyalkar was a gifted
performer, but had difficulty catching up to the pace of the acting and timing the senior cast members had long established with each other. He was written out
of the show at the end of the season. In the beginning of season 8, it was briefly explained that Billy had gone to live with another foster family.
</item 1>

<item 2>
Streets of Fire
E.G. Daily who played Baby Doll says it was ``a very frustrating thing for me ''to not sing in the film`` Because Diane Lane was singing, and I remember
thinking, ``Ah!'' It was so frustrating for me. It was painful. Because I wanted to be on that stage singing with those guys... But back then I always played
those quirky characters. I did n't get those fancy leads. I got those best friend of the leads, quirky, funny characters. Hookers with a heart of gold. Weirdos.
''
</item 2>

<item 3>
The Vet's Daughter
"The Vet's Daughter" is the fictional tale of Alice Rowlands, the daughter of a South London veterinarian in the Edwardian era. Alice's father is a bully who
rules their repressed house through terror. Alice's frail mother dies and is swiftly replaced in the family home by her father's brash and sexually savvy new
girlfriend. The confusion and abuse heaped on Alice combined with her ultimate optimism lead to her discovering her own occult powers, with disastrous results.
The quality of the writing and of that "innocent eye which observes with childlike simplicity the most fantastic or the most ominous occurrence" was praised by
Graham Greene.
</item 3>

<item 4>
Shelby Corcoran
Shelby Corcoran is a recurring fictional character from the Fox musical comedy - drama series Glee. Portrayed by actress Idina Menzel, Shelby was introduced in
the fourteenth episode of the show as the coach of Vocal Adrenaline, a rival show choir to New Directions, the show's primary musical group. Fans had lobbied
for Menzel to be cast as Rachel Berry's (Lea Michele) biological mother, due to the strong physical resemblance between Menzel and Michele. After it is revealed
that Shelby is, in fact, Rachel's biological mother, Shelby discloses that she had signed a contract that stated that she could not seek out her daughter until
she was eighteen. She tells Rachel that instead of trying to act like mother and daughter, they should just be grateful that they have met, and maintain their
distance.
</item 4>

<item 5>
The Miracle Child
The Miracle Child (French: L'enfant du miracle) is a 1932 French science fiction film based on a play of the same name by Robert Charvay and Paul Gavault. The
plot of the film centers around a widow named Blanche Montel who endeavours to find a man with whom to produce a child so that she can pretend that the child
was her late husband's and so inherit a fortune. In a scene which has been cited as particularly humorous, a few characters interrupt a Spiritualist séance and
are subsequently believed to be ghosts. Ginette Leclerc's minor role in "The Miracle Child" was one of her first acting roles in a long and successful career.
</item 5>

<item 6>
Jenna Boyd
Jenna Boyd was born in Bedford, Texas and moved with her parents and younger brother Cayden (also an actor) to Los Angeles to pursue her acting career. After a
few small roles on television and film, Boyd's big break came when she was cast in The Missing, alongside Cate Blanchett and Evan Rachel Wood. Boyd's
performance was praised in critical reviews of this film, although the film itself was not particularly well received. Previously she had been in Dickie
Roberts: Former Child Star playing the daughter of a family hired by the title character (David Spade) to help him recapture his childhood. In 2005 Boyd played
the Leukemia - suffering Bailey Graffman in The Sisterhood of the Traveling Pants. Her recent roles include the Lifetime miniseries The Gathering in which she
played the daughter of a doctor (Peter Gallagher) searching for his wife and in the Ghost Whisperer episode ``Children of Ghosts ''she played a troubled
teenager living in a foster home. In 2017, she played Paige Hardaway, the`` practice girlfriend'' of the autistic main character, Sam Gardner, in the Netflix
Original Series Atypical.
</item 6>

<item 7>
The Jacksons: An American Dream
Lawrence Hilton - Jacobs - Joseph Jackson Angela Bassett - Katherine Jackson Holly Robinson Peete - Diana Ross Margaret Avery - Martha Scruse Billy Dee Williams
- Berry Gordy Vanessa Williams - Suzanne de Passe Wylie Draper - Michael Jackson Abolade David Olatunde - Michael Jackson (baby) Alex Burrall - Michael Jackson
(ages 6 -- 8) Jason Weaver - Michael Jackson (ages 9 -- 14) Colin Steele - Jermaine Jackson Jermaine Jackson II - Jermaine Jackson (ages 10 -- 17) Terrence
Howard - Jackie Jackson Bumper Robinson - Jackie Jackson (ages 12 -- 16) Monica Calhoun - Rebbie Jackson Ebonie Smith - La Toya Jackson Kelli Martin - La Toya
Jackson (ages 8 -- 10) Angel Vargas - Tito Jackson Shakiem Jamar Evans - Tito Jackson (ages 11 -- 15) Maya Nicole Johnson - Janet Jackson Monica Allison - Hazel
Gordy Robert Redcross - Randy Jackson Nicolas Phillips - Randy Jackson (age 7 - 9) Marcus Maurice - Marlon Jackson Floyd Myers, Jr.
</item 7>

<item 8>
List of American Horror Story: Roanoke characters
He offers to bring Lee to her daughter, but only for $25,000, causing an enraged Matt evicts him from their property, accusing him of being a fraud. In an
attempt to prove he is n't, he displays knowledge of Lee's oldest daughter, Emily. Lee continues to seek his services, and has him negotiate the return of
Flora. He makes a deal with the Butcher that Flora will be returned if they move out of the house. While taking an Uber back to his hotel, he sees Flora run
across the road. He abandons the Uber and pursues her in the woods, but is captured by the Butcher and her acolytes, and is killed and disemboweled for their
first sacrifice.
</item 8>

<item 9>
Josh LaBove
Joshua Labove (born March 22, 1986 in Manhasset, New York) has often been credited in TV and film performances as a child actor in the late 1980s and 1990s.
</item 9>

<item 10>
Jenny Slate
Jenny Sarah Slate (born March 25, 1982) is an American comedian, actress, voice actress and author, best known for her role as Donna Stern in Obvious Child, as
well as being the co-creator of the Marcel the Shell with Shoes On short films and children's book series. She is also known for being a cast member on Saturday
Night Live for the 2009 / 10 season and for her appearances in shows such as House of Lies, Married, Parks and Recreation, Bob's Burgers, Hello Ladies, Kroll
Show, and Girls.
</item 10>

<item 11>
Naked Dave
Naked Dave (The Naked Dave Project) refers to a series of paintings created by Laura Molina, inspired by her relationship with the late illustrator and
Rocketeer creator, Dave Stevens (1955-2008). A five-month-long relationship between the artists ended in early December, 1978 after she miscarried their child
at eleven weeks. Molina started the series in 1993 after an attempted reconciliation initiated by Stevens failed to settle things between them.
</item 11>

<item 12>
Theo Carver
The character was created by then head writer Dena Higley and introduced as the newborn son of Salem's mayor Abe Carver and his doctor wife, Lexie Carver. Child
actors, Chase and Tyler Johnson appeared in the role from 2003 to 2004, Kavi Faquir from 2006 to 2007, and Amyrh Harris in 2007. In 2008, child actor Terrell
Ransom, Jr. stepped into the role as the character was diagnosed with autism. Theo's autism diagnosis proved to be the character's most significant storyline as
well as his close friendship with Ciara Brady. Ransom was beloved by fans and critics and also earned two Young Artist Award nominations for his portrayal of
Theo.
</item 12>

<item 13>
Ricky Wilde
Ricky Wilde (born Richard James Reginald Steven Smith, 6 November 1961, sometimes credited as Ricki Wilde) is a British songwriter, musician, record producer
and brother of singer Kim Wilde, and son of the singer and actor, Marty Wilde.
</item 13>

<item 14>
June Rochelle
June Rochelle is an American contemporary gospel singer, songwriter, executive media producer, editor, and talent scout from Indianapolis, Indiana. Her music
infuses gospel, soul, pop, r&b, and jazz. Her debut album, "Changing Places", garnered a Grammy ballot. Her next albums are "Play This", and "June Rochelle
Christmas" ' Rochelle is the first African-American to headline ABC's-RTV6 Circle of Lights. She was previously a backing vocalist for Diana Ross and Celine
Dion. June Rochelle is also the founder of "Good Deeds People" a "public-benefit" charity and June Rochelle Media.
</item 14>

<item 15>
List of American Horror Story: Roanoke characters
Cricket Marlowe (portrayed by Leslie Jordan in My Roanoke Nightmare) is a famous medium who assists Lee in finding her lost daughter, Flora. Hailing from New
Orleans, Cricket has assisted on several missing persons cases with the FBI who first discovered his gift when he was nine and found keys for his grandmother.
After intercepting that there was a lost child on Roanoke Island, Cricket arrives at Shelby, Lee, and Matt's home, offering his assistance in the search for
Flora. While Lee initially was n't convinced Cricket could be of any use, she is persuaded of his abilities when he correctly identifies the place in her her
and Lee found Flora when she was hiding, as well as identifying Priscilla, an entity in which Flora had been in contact with, of which nobody knew what it was.
He summons the Butcher to learn of Flora's whereabouts, and is informed that she is being hidden by Priscilla so the Butcher wo n't kill her.
</item 15>

<item 16>
Michelle Magorian
Michelle Magorian was born in Portsmouth, Hampshire, and is of Armenian origin. She lived in Singapore and Australia from age seven to nine. As a child she
spent as much time as possible in the King's Theatre in Portsmouth and her ambition was to become an actress. After three years of study at the Rose Bruford
College of Speech and Drama, she spent two years at Marcel Marceau's L'école Internationale de Mime in Paris. From there she launched into a professional acting
career and spent a few years touring all over the country - from Scotland to Devon and then Yorkshire - working in repertory companies, taking any part she
could. Michelle's worst stage part was playing Orinoco in "The Wombles" musical. All this time she had been secretly writing stories. When she was 24 she became
interested in children's books, and decided to write one herself.
</item 16>

<item 17>
Ben Castle
Ben Castle (born 1973) is a British jazz musician, the younger son of television presenter and entertainer Roy Castle (1932–1994) and his wife Fiona (born
1940). He placed first in the Jazz category of the 2003 International Songwriting Competition with his song "The Heckler".
</item 17>

<item 18>
The Bodyguard (1992 film)
Frank, Rachel, Rachel's driver Henry (Christopher Birt), Rachel's son Fletcher (DeVaughn Nixon), and her sister Nicki (Michele Lamar Richards) then travel to a
large lakefront cabin in the mountains, the home of Frank's father, Herb (Ralph Waite). The next day, Fletcher is almost killed when a bomb explodes inside the
boat he rode moments before. After finding footprints around the cabin and sabotaged automobiles, Frank realizes that Rachel's stalker has followed them. After
securing the house for the night, Frank learns that Rachel's obsessive stalker and the person trying to kill her are not the same person. Angry and drunk, Nicki
admits that during a drug - induced fit of jealousy she hired a hitman to kill Rachel, but that the letters from the stalker came before that. However, she can
not call it off because she does not know the killer's identity.
</item 18>

<item 19>
This Child
This Child is the second album by Susan Aglukark, released in 1995. The album was Susan's commercial breakthrough in Canada, spawning chart hits with "O Siem"
and "Hina Na Ho (Celebration)", and making Susan the first Inuk performer ever to have a Top 40 hit.
</item 19>

<item 20>
Colleen Ballinger
Ballinger then purchased a new home in Encino, California. Ballinger met actor Erik Stocklin in 2016 when she cast him to play Miranda's love interest in Haters
Back Off. The couple began dating by early 2018 and confirmed the relationship publicly in June 2018. Later the same month, Ballinger announced that she and
Stocklin are engaged and expecting their first child.
</item 20>

<item 21>
Audrey Rose (novel)
Audrey Rose is a novel written by Frank De Felitta, published in 1975. about a couple confronted with the idea that their young daughter might be the
reincarnation of another man's child. The book was inspired by an incident in which De Felitta's young son began displaying unusual talents and interests,
leading an occultist to suggest to De Felitta that the child might be remembering a previous life. The book was followed by a 1982 sequel, "For Love of Audrey
Rose".
</item 21>

<item 22>
Remember When: The Anthology
Remember When: The Anthology is a DVD featuring a collection of live performances by Harry Chapin. It features commentary by his children Joshua and Jennifer,
as well as his widow Sandy in between some performances. There are eleven performances by Harry, and one by his daughter, Jennifer (I Wonder What Would Happen
to This World).
</item 22>

<item 23>
List of The Young and the Restless cast members
The Young and the Restless is an American television soap opera, created by William J. Bell and Lee Phillip Bell for CBS. It first aired on March 26, 1973. The
longest - running current cast member is Doug Davidson, who has portrayed private investigator Paul Williams since May 23, 1978. Jeanne Cooper, who portrayed
the soap opera's matriarch Katherine Chancellor, holds the record for the series' longest - running cast member, airing from November 1973 until her death in
May 2013. Melody Thomas Scott and Eric Braeden, who portray Nikki and Victor Newman, are the second and third longest - running cast members, having joined in
February 1979 and February 1980, respectively. Kate Linder has portrayed Esther Valentine since April 1982, and rounds out the series' top four longest -
running cast members. The following list is of cast members who are currently on the show: both main and recurring members, as well as those who are debuting,
departing or returning from the series.
</item 23>

<item 24>
Taylor Armstrong
Taylor Armstrong Armstrong at the 2012 GQ Men of the Year Awards Shana Lynette Hughes (1971 - 06 - 10) June 10, 1971 (age 46) Independence, Kansas, United
States Residence Beverly Hills, California, United States Other names Shana Taylor, Shana Ford, Taylor Ford Occupation Television personality, philanthropist
Years active 2010 -- present Known for The Real Housewives of Beverly Hills Spouse (s) Russell Armstrong (2005 -- 2011; his death) John Bluher (2014 -- present)
Children
</item 24>

<item 25>
Andy Barclay
Andy Barclay Child's Play character Andy in Child's Play 2 First appearance Child's Play Created by Don Mancini Portrayed by Alex Vincent (1 - 2, 6 - 7) Justin
Whalin (3) Information Full name Andrew William Barclay Gender Male Family Karen Barclay (mother) Mr. Barclay (deceased father) Michael Norris (stepfather) Kyle
(foster sister) Phil Simpson (deceased foster father) Joanne Simpson (deceased foster mother) Nationality American
</item 25>

<item 26>
Susan Banks
Kristen's attempt to force Susan into giving the child back ends with the death of Susan's identical sister, Penelope Kent. Fearing she'll be charged with
murder, Kristen pretends to be Susan and is forced to marry Susan's boyfriend, Edmund Crumb (Adam Caine). In the meantime, ``Susan ''and Edmund go on a
honeymoon and Laura is arrested for Kristen's murder. Edmund admits to Kristen's`` murder'' and they soon run into the real Susan who explains that Kristen sold
her into a harem; it is then revealed that the dead person was Susan's other sibling, Penelope Kent. To get revenge against Kristen, Susan exchanges her freedom
for Kristen to be sold to the harem.
</item 26>

<item 27>
Cristin Milioti
Cristin Milioti (born August 16, 1985) is an American actress and vocalist. She has worked in Broadway theatre productions such as That Face, Stunning, and the
Tony Award - winning musical Once. She also played the titular Mother on the sitcom How I Met Your Mother from 2013 to 2014, Teresa Petrillo Belfort in the 2013
film The Wolf of Wall Street, and Betsy Solverson in the second season of Fargo (2015). She has won a Grammy Award and has been nominated for a Tony Award.
</item 27>

<item 28>
Jacoby Shaddix
Shaddix served as the host of the MTV show "Scarred" for the entirety of the show's cycle, presenting both seasons and all 20 episodes of the show, which
spanned from April 10 to September 18, 2007. Shaddix would ultimately leave the show due to touring demands with Papa Roach. The name of the show was based on
the Papa Roach song "Scars".
</item 28>

<item 29>
Carmen Smith
Carmen Smith (born 1984) is an Australian singer/songwriter who rose to prominence after appearing in the first season of "The Voice Australia".
</item 29>

<item 30>
Kidnapping of Colleen Stan
In 1996, American rock band Elysian Fields released a song titled ``Jack in the Box ''for their debut studio album, Bleed Your Cedar, which was made available
for purchase that same year. Its lyrical content delves into Stan's experience of being imprisoned by Cameron in the box under the bed he shared with his wife,
and alludes to the power he had over her. The case inspired the name for Richard Ramirez's Texas experimental noise group Black Leather Jesus. In 2012, a short
opera piece composed by Patrik Jarlestam and Jonas Bernander was based on the kidnapping, and premiered in Stockholm, Sweden under the name of Den 4444: e dagen
(The 4444th day). Additionally, the main plot of The Poughkeepsie Tapes (2007) was based on this case. An updated version of Stan's story, Colleen Stan, The
Simple Gifts of Life by Jim Green, was published in 2009. On September 10, 2016, a television movie based on the case titled Girl in the Box premiered on
Lifetime Network; the movie was followed by a two - hour documentary called Colleen Stan: Girl in the Box.
</item 30>

<item 31>
Casper (film)
Christina Ricci as Kathleen ``Kat ''Harvey, Dr. James Harvey's 13 - year - old daughter and Casper's love interest, who has lost her mother and wants to make a
friend.
</item 31>

<item 32>
The Phantom of the Opera
In Paris in the 1880s, the Palais Garnier opera house is believed to be haunted by an entity known as the Phantom of the Opera, or simply the Opera Ghost. A
stagehand named Joseph Buquet is found hanged and the rope around his neck goes missing. At a gala performance for the retirement of the opera house's two
managers, a young little - known Swedish soprano, Christine Daaé, is called upon to sing in the place of the Opera's leading soprano, Carlotta, who is ill, and
her performance is an astonishing success. The Vicomte Raoul de Chagny, who was present at the performance, recognizes her as his childhood playmate and recalls
his love for her. He attempts to visit her backstage, where he hears a man complimenting her from inside her dressing room. He investigates the room once
Christine leaves, only to find it empty.
</item 32>

<item 33>
Joey Johnson (Days of Our Lives)
Joey Johnson is a fictional character from Days of Our Lives, an American soap opera on the NBC network, currently portrayed by James Lastovic. Introduced in
2008, Joey was created by head writers Dena Higley and Victor Gialanella as the youngest child of supercouple, Steve ``Patch ''Johnson and Kayla Brady (Stephen
Nichols and Mary Beth Evans). The role was originated by siblings Brody and Jonas -- who vacated the role in 2009 when the character was written out. Child
actor, Jadon Wells appeared in the role of Joey on a recurring basis from 2012 to 2014. In 2015, the character was rapidly aged to 16 when Lastovic stepped into
the role. Joey returns having skipped out on boarding school suffering from abandonment issues. It is later revealed that Joey has secretly been conspiring with
Ava Vitali (Tamara Braun) to orchestrate Patch and Kayla's reunion. Unbeknownst to Joey, Ava is his father's ex-lover and has caused quite a bit of trouble for
Kayla and the rest of the Brady family.
</item 33>

<item 34>
Angel (Sarah McLachlan song)
``Angel ''is a song by Canadian singer - songwriter Sarah McLachlan about the heroin overdose death of Jonathan Melvoin (1961 - 1996), the Smashing Pumpkins
touring keyboard player. as McLachlan explained on VH1 Storytellers. The song first appeared on Surfacing, the Canadian singer's 1997 album. It is sometimes
mistitled as`` In the Arms of an Angel'' or ``Arms of the Angel ''.
</item 34>

<item 35>
Victim of Romance
Victim of Romance is singer and songwriter Michelle Phillips' first and only solo album, and was released in February 1977 (see 1977 in music). The record was
unsuccessful and Phillips (previously with The Mamas & the Papas) then favored her acting career. The front cover photography was by Terry O'Neill.
</item 35>

<item 36>
Invisible Child
Invisible Child is a 1999 American television drama film starring Rita Wilson as a mother who imagines she has three children when she has only two. Fearing his
wife may be institutionalized because of her delusional disorder, her husband goes along with this charade as though it is perfectly normal. The 10-year-old
daughter assists her father in facilitating the delusion. The youngest child seems to really believe that he has a sister named "Maggie." They hire a nanny who
initially goes along with the family's unusual situation, but she becomes concerned about the effects on the real children and reports the family to child
protective services.
</item 36>

<item 37>
Snapper Foster
Snapper Foster is a fictional character on the CBS daytime soap opera The Young and the Restless. An original character since the show's inception, the role was
played by William Gray Espy from March 26, 1973 to July 1975, and David Hasselhoff from 1975 to May 1982. Espy briefly reprised the character from February 28,
2003 to March 5, 2003, and Hasselhoff briefly reprised the role from June 15 -- 21, 2010.
</item 37>

<item 38>
She's Out of My Life
``She's Out of My Life ''is a song written by American songwriter Tom Bahler and performed by American recording artist Michael Jackson. Although it has been
claimed that Bahler wrote the song about Karen Carpenter, Bahler stated,`` The fact is, I had already written that song by the time Karen and I became romantic.
That song was written more about Rhonda Rivera... Rhonda and I had been together for two years, and it was after we broke up that I started dating Karen.'' The
song has been covered by a variety of artists, including Patti LaBelle, Ginuwine, 98 °, S Club 7, Barbara Mandrell, Daniel Evans, Nina, Willie Nelson, Josh
Groban, and Karel Gott.
</item 38>

<item 39>
List of show business families
Actress / director / singer Phylicia Rashād is the older sister of performer Debbie Allen, who is married to former NBA basketball player, Norm Nixon. Phylicia
Rashād is the former spouse of both Victor Willis, former lead singer of the group Village People, and former NFL football player turned sportscaster, Ahmad
Rashād. Phylicia and Ahmad Rashād are the parents of actress Condola Rashād.
</item 39>

<item 40>
Her Mother's Hope
Her Mother's Hope is a fictional romance novel written by Francine Rivers in 2010. The novel made the New York Time's Best Sellers List in April 2010.
</item 40>

<item 41>
Bryton James
Bryton Eric McClure (born August 17, 1986), also credited as Bryton James and Bryton, is an American actor, voice artist and singer. As a child actor, he played
Richie Crawford on the ABC / CBS sitcom, Family Matters. He currently plays Devon Hamilton on the CBS soap opera The Young and the Restless.
</item 41>

<item 42>
Getting Away with Murder (song)
"Getting Away with Murder" is the first single from the band Papa Roach's third album, "Getting Away with Murder". The song shows the band's new sound, the
sound of the song is hard rock instead of their previous nu metal sound. The song also features no rapping at all, something that was used in Papa Roach's
previous singles. The video is performance-based, showing the band playing in a Stock Exchange Hall with references filled with fans (including sexual imagery
which led the band's lead singer Jacoby Shaddix to describe the video as "stocks and bondage" in an MTV2 interview). It was directed by Motion Theory. The song
is also the former theme song for "WWE Tough Enough". It was featured in the 2004 video game "" It was also featured in the video game "MX vs. ATV Unleashed" in
2005.
</item 42>

<item 43>
Shelby Corcoran
Shelby Corcoran is a recurring fictional character from the Fox musical comedy-drama series "Glee". Portrayed by actress Idina Menzel, Shelby was introduced in
the fourteenth episode of the show as the coach of Vocal Adrenaline, a rival show choir to New Directions, the show's primary musical group. Fans had lobbied
for Menzel to be cast as Rachel Berry's (Lea Michele) biological mother, due to the strong physical resemblance between Menzel and Michele. After it is revealed
that Shelby is, in fact, Rachel's biological mother, Shelby discloses that she had signed a contract that stated that she could not seek out her daughter until
she was eighteen. She tells Rachel that instead of trying to act like mother and daughter, they should just be grateful that they have met, and maintain their
distance.
</item 43>

<item 44>
Romance on Film, Romance on Broadway
Romance on Film, Romance on Broadway is a 2000 album by American vocalist Michael Feinstein arranged by Alan Broadbent and John Oddo. It was Feinstein's third
album for the Concord label.
</item 44>

<item 45>
Marla Adams
Marla Adams (born August 28, 1938; Ocean City, New Jersey) is an American television actress, best known for her roles as Belle Clemens on The Secret Storm,
from 1968 to 1974, and as Dina Abbott Mergeron on The Young and the Restless. As Belle Clemens, she was the show's reigning villainess for the last years of its
run, stopping at almost nothing to destroy the life of the show's leading heroine, Amy Ames. Like Vicky and Dorian later on One Life to Live, the two rivals
were at one time related through marriage. As Dina Abbott on The Young and the Restless from 1983 to 1986, in 1991 and again in 1996, she caused major
disruptions in the lives of her three children and ex-husband John Abbott and his wife Jill. She reprised her role as Dina for three episodes on The Young and
the Restless in 2008 when Katharine Chancellor was presumed dead. In May 2017, Adams returned to The Young and the Restless. The following March, Adams'
performance garnered her an Emmy Nomination for Best Supporting Actress.
</item 45>

<item 46>
Scott Gross
Scott Gross is an American musician, guitarist, composer, producer, audio engineer and writer known as a member of the band From Autumn To Ashes and owner and
founder of Hit And Run Studios in Long Island, New York. Before From Autumn To Ashes he was in a local band called Who's To Blame with Francis Mark. Gross was
one of the songwriters in From Autumn To Ashes and also wrote lyrics for the first two albums along with Perri and Mark.
</item 46>

<item 47>
The One That Got Away (Katy Perry song)
Rob Sheffield from Rolling Stone stated that when Perry sings,' I was June, and you were my Johnny Cash, '`` it's understood that she's thinking of the scrubbed
- up Hollywood version of June and Johnny, from Walk the Line.'' In 2017, the singer revealed that ``The One That Got Away ''was about Josh Groban.
</item 47>

<item 48>
Jenna Boyd
Jenna Boyd was born in Bedford, Texas and moved with her parents and younger brother Cayden (also an actor) to Los Angeles to pursue her acting career. After a
few small roles on television and film, Boyd's big break came when she was cast in The Missing, alongside Cate Blanchett and Evan Rachel Wood. Boyd's
performance was praised in critical reviews of this film, although the film itself was not particularly well received. Previously she had been in Dickie
Roberts: Former Child Star playing the daughter of a family hired by the title character (David Spade) to help him recapture his childhood. In 2005 Boyd played
the Leukemia - suffering Bailey Graffman in The Sisterhood of the Traveling Pants. Her recent roles include the Lifetime miniseries The Gathering in which she
played the daughter of a doctor (Peter Gallagher) searching for his wife and in the Ghost Whisperer episode ``Children of Ghosts ''she played a troubled
teenager living in a foster home. In 2017, she played Paige Hardaway, the`` practice girlfriend'' of the autistic main character, Sam Gardener, in the Netflix
Original Series Atypical.
</item 48>

<item 49>
Megan McCafferty
Megan Fitzmorris McCafferty (born 1973) is an American author known for "The New York Times" bestselling Jessica Darling series of young adult novels published
between 2001 and 2009. McCafferty gained international attention in 2006 when novelist Kaavya Viswanathan was accused of plagiarizing the first two Jessica
Darling novels.
</item 49>

<item 50>
Lina Medina
Medina has never revealed the father of the child nor the circumstances of her impregnation. Escomel suggested that she might not actually know herself, as she
"couldn't give precise responses". Lina's father was arrested on suspicion of child sexual abuse, but he was released due to lack of evidence and the biological
father was never identified. Her son grew up healthy. He died in 1979 at the age of 40.In young adulthood, Medina worked as a secretary in the Lima clinic of
Lozada, which gave her an education and helped put her son through high school. She married Raúl Jurado, who fathered her second son in 1972. As of 2002, they
lived in a poor district of Lima known as "Chicago Chico". She refused an interview with Reuters that year, just as she had turned away many reporters in years
past.
</item 50>
=== END ITEM id=706c017d9d8d38de ===

=== ITEM id=600c3949c998fa54 ===
Gold sentences and facts:
Sentence 0: Pakistan's estimated population as of August 25, 2017 was 207.77 million people, making it the world's fifth-most - populous country, just behind Indonesia and slightly ahead of Brazil. During 1950 -- 2011, Pakistan's urban population expanded over sevenfold, while the total population increased by over fourfold. In the past, the country's population had a relatively high growth rate that has been changed by moderate birth rates. Between 1998 - 2017, the average population growth rate stood at 2.40%.
  Fact 0.0: Pakistan's estimated population as of August 25, 2017 was 207.77 million people.
  Fact 0.1: Pakistan is the world's fifth-most-populous country.
  Fact 0.2: Pakistan is just behind Indonesia in population.
  Fact 0.3: Pakistan is slightly ahead of Brazil in population.
  Fact 0.4: During 1950-2011, Pakistan's urban population expanded over sevenfold.
  Fact 0.5: During 1950-2011, Pakistan's total population increased by over fourfold.
  Fact 0.6: In the past, Pakistan's population had a relatively high growth rate.
  Fact 0.7: Pakistan's relatively high past growth rate has been changed by moderate birth rates.
  Fact 0.8: Between 1998-2017, Pakistan's average population growth rate stood at 2.40%.
Sentence 1: Bedari, a Pakistani Urdu black and white film, was a classic melodious film of 1956.This film had an identical plot and the songs like Indian film Jagriti (1954), with replacement of some words, and music were taken directly from Jagriti as well. Rattan Kumar (Syed Nazir Ali), who had moved to Pakistan with his family, acted in Bedari also. When 'Bedari' was released in Pakistan in 1956, it too made fabulous business in the first few weeks of exhibition. However, it dawned upon the Pakistani cinemagoers that they were watching a plagiarized film. There was a mass uproar that caused public demonstrations against exhibition of the plagiarized film. The Censor Board of Pakistan immediately put a ban on this film.
  Fact 1.0: Bedari is a Pakistani Urdu black and white film.
  Fact 1.1: Bedari was a classic melodious film of 1956.
  Fact 1.2: Bedari had an identical plot to the Indian film Jagriti (1954).
  Fact 1.3: Bedari had songs like those of the Indian film Jagriti (1954), with replacement of some words.
  Fact 1.4: Bedari's music was taken directly from Jagriti.
  Fact 1.5: Rattan Kumar (Syed Nazir Ali) had moved to Pakistan with his family.
  Fact 1.6: Rattan Kumar acted in Bedari.
  Fact 1.7: Bedari was released in Pakistan in 1956.
  Fact 1.8: Bedari made fabulous business in the first few weeks of exhibition in Pakistan.
  Fact 1.9: Pakistani cinemagoers realized they were watching a plagiarized film.
  Fact 1.10: There was a mass uproar that caused public demonstrations against exhibition of the plagiarized film.
  Fact 1.11: The Censor Board of Pakistan immediately put a ban on Bedari.

Retrieved items:
<item 1>
Demographics of Pakistan
Pakistan's estimated population as of August 25, 2017 was 207.77 million people, making it the world's fifth-most - populous country, just behind Indonesia and
slightly ahead of Brazil. During 1950 -- 2011, Pakistan's urban population expanded over sevenfold, while the total population increased by over fourfold. In
the past, the country's population had a relatively high growth rate that has been changed by moderate birth rates. Between 1998 - 2017, the average population
growth rate stood at 2.40%.
</item 1>

<item 2>
Demographics of China
China is the most populated country in the world and its national population density (137 / km) is similar to those of Switzerland and the Czech Republic. The
overall population density of China conceals major regional variations, the western and northern part have a few million people, while eastern half has about
1.3 billion. The vast majority of China's population lives near the east in major cities.
</item 2>

<item 3>
Nigeria
The Nigerian film industry is known as Nollywood (a portmanteau of Nigeria and Hollywood) and is now the 2nd-largest producer of movies in the world. Nigerian
film studios are based in Lagos, Kano and Enugu, forming a major portion of the local economy of these cities. Nigerian cinema is Africa's largest movie
industry in terms of both value and the number of movies produced per year. Although Nigerian films have been produced since the 1960s, the country's film
industry has been aided by the rise of affordable digital filming and editing technologies.
</item 3>

<item 4>
World population
10 most populous countries Rank Country / Territory Population Date Approx.% of world population Source China 1,390,040,000 March 29, 2018 18.3% India
1,329,760,000 March 29, 2018 17.5% United States 326,870,000 March 29, 2018 4.29% Indonesia 261,600,000 October 31, 2016 3.44% 5 Pakistan 211,059,000 March 29,
2018 2.77% 6 Brazil 208,846,000 March 29, 2018 2.74% 7 Nigeria 188,500,000 October 31, 2016 2.48% 8 Bangladesh 164,237,000 March 29, 2018 2.16% 9 Russia
146,773,226 June 1, 2017 1.93% 10 Japan 126,670,000 September 1, 2017 1.66%
</item 4>

<item 5>
Israel
The population of Israel was estimated in 2017 to be 8,777,580 people, of whom 74.7% were Jewish, 20.8% Arab and 4.5% others.
</item 5>

<item 6>
Buddhism by country
Buddhism is a religion practiced by an estimated 488 million in the world, 495 million, or 535 million people as of the 2010s, representing 9% to 10% of the
world's total population.
</item 6>

<item 7>
Saudi Arabia
As of 2017, the population is 33 million. The state's official language is Arabic.
</item 7>

<item 8>
Bedari
Bedari, a Pakistani Urdu black and white film, was a classic melodious film of 1956.This film had an identical plot and the songs like Indian film Jagriti
(1954), with replacement of some words, and music were taken directly from Jagriti as well. Rattan Kumar (Syed Nazir Ali), who had moved to Pakistan with his
family, acted in Bedari also. When 'Bedari' was released in Pakistan in 1956, it too made fabulous business in the first few weeks of exhibition. However, it
dawned upon the Pakistani cinemagoers that they were watching a plagiarized film. There was a mass uproar that caused public demonstrations against exhibition
of the plagiarized film. The Censor Board of Pakistan immediately put a ban on this film.
</item 8>

<item 9>
Switzerland
In 2012, resident foreigners made up 23.3% of the population. Most of these (64%) were from European Union or EFTA countries. Italians were the largest single
group of foreigners with 15.6% of total foreign population. They were closely followed by Germans (15.2%), immigrants from Portugal (12.7%), France (5.6%),
Serbia (5.3%), Turkey (3.8%), Spain (3.7%), and Austria (2%). Immigrants from Sri Lanka, most of them former Tamil refugees, were the largest group among people
of Asian origin (6.3%). Additionally, the figures from 2012 show that 34.7% of the permanent resident population aged 15 or over in Switzerland, i.e. 2,335,000
persons, had an immigrant background. A third of this population (853,000) held Swiss citizenship. Four fifths of persons with an immigration background were
themselves immigrants (first generation foreigners and native-born and naturalised Swiss citizens), whereas one fifth were born in Switzerland (second
generation foreigners and native-born and naturalised Swiss citizens).
</item 9>

<item 10>
World population
In demographics, the world population is the total number of humans currently living. The world population was estimated to have reached 7.6 billion as of
December 2017. The India estimates it will further increase to 11.8 billion by the year 2100.
</item 10>
=== END ITEM id=600c3949c998fa54 ===

=== ITEM id=1d7dbfb210e59c4a ===
Gold sentences and facts:
Sentence 0: Darlings of the Gods is a 1989 Australian mini series about the 1948 trip to Australia by Laurence Olivier and Vivien Leigh and the Old Vic Company, where Olivier and Leigh met Peter Finch.
  Fact 0.0: Darlings of the Gods is a 1989 Australian mini series.
  Fact 0.1: Darlings of the Gods is about the 1948 trip to Australia by Laurence Olivier and Vivien Leigh and the Old Vic Company.
  Fact 0.2: In Darlings of the Gods, Olivier and Leigh met Peter Finch during the 1948 trip to Australia.
Sentence 1: Vivien Leigh (born Vivian Mary Hartley, and also known as Lady Olivier after 1947; 5 November 1913 -- 8 July 1967) was an English stage and film actress. She won two Academy Awards for Best Actress for her iconic performances as Scarlett O'Hara in Gone with the Wind (1939) and Blanche DuBois in the film version of A Streetcar Named Desire (1951), a role she had also played on stage in London's West End in 1949. She also won a Tony Award for her work in the Broadway musical version of Tovarich (1963).
  Fact 1.0: Vivien Leigh was born Vivian Mary Hartley.
  Fact 1.1: Vivien Leigh was also known as Lady Olivier after 1947.
  Fact 1.2: Vivien Leigh was born on 5 November 1913.
  Fact 1.3: Vivien Leigh died on 8 July 1967.
  Fact 1.4: Vivien Leigh was an English stage and film actress.
  Fact 1.5: Vivien Leigh won two Academy Awards for Best Actress.
  Fact 1.6: Vivien Leigh won an Academy Award for her performance as Scarlett O'Hara in Gone with the Wind (1939).
  Fact 1.7: Vivien Leigh won an Academy Award for her performance as Blanche DuBois in the film version of A Streetcar Named Desire (1951).
  Fact 1.8: Vivien Leigh played Blanche DuBois on stage in London's West End in 1949.
  Fact 1.9: Vivien Leigh won a Tony Award for her work in the Broadway musical version of Tovarich (1963).

Retrieved items:
<item 1>
Scarlett O'Hara
Scarlett O'Hara Scarlett O'Hara as portrayed by Vivien Leigh in the 1939 film adaptation of Gone with the Wind First appearance Gone with the Wind Created by
Margaret Mitchell Portrayed by Vivien Leigh (Gone with the Wind) Joanne Whalley (Scarlett) Information Full name Katie Scarlett O'Hara Gender Female Family
Gerald O'Hara (father, deceased) Ellen Robillard O'Hara (mother, deceased) Susan Elinor ``Suellen ''O'Hara Benteen (sister) Caroline Irene`` Carreen'' O'Hara
(sister) Gerald O'Hara Jr. (name of 3 brothers, all deceased) Spouse (s) Charles Hamilton (1st; deceased) Frank Kennedy (2nd; deceased) Rhett Butler (3rd)
Children Wade Hampton Hamilton (son with Charles) Ella Lorena Kennedy (daughter with Frank) Eugenie Victoria ``Bonnie Blue ''Butler (daughter with Rhett;
deceased) Katie Colum`` Cat'' Butler (daughter with Rhett in Scarlett) Relatives Langston Butler (father - in - law named in Scarlett;
</item 1>

<item 2>
Gone with the Wind (film)
Cinematographer Lee Garmes began the production, but on March 11, 1939 -- after a month of shooting footage that Selznick and his associates regarded as ``too
dark ''-- was replaced with Ernest Haller, working with Technicolor cinematographer Ray Rennahan. Garmes completed the first third of the film -- mostly
everything prior to Melanie having the baby -- but did not receive a credit. Most of the filming was done on`` the back forty'' of Selznick International with
all the location scenes being photographed in California, mostly in Los Angeles County or neighboring Ventura County. Tara, the fictional Southern plantation
house, existed only as a plywood and papier - mâché facade built on the Selznick studio lot. For the burning of Atlanta, new false facades were built in front
of the Selznick backlot's many old abandoned sets, and Selznick himself operated the controls for the explosives that burned them down. Sources at the time put
the estimated production costs at $3.85 million, making it the second most expensive film made up to that point, with only Ben - Hur (1925) having cost more.
</item 2>

<item 3>
Melanie Hamilton
Melanie Hamilton Wilkes is a fictional character first appearing in the novel "Gone with the Wind" by Margaret Mitchell. In the 1939 film she was portrayed by
Olivia de Havilland. Melanie is Scarlett O'Hara's sister-in-law and eventually her best friend.
</item 3>

<item 4>
Scarlett O'Hara
deceased) Eleanor Butler (mother - in - law in sequel Scarlett) Ross Butler (brother - in - law named in Scarlett) Rosemary Butler (sister - in - law) Pauline
Robillard (maternal aunt) Eulalie Robillard (maternal aunt) Philippe Robillard (cousin of her mother) James O'Hara (paternal uncle) Andrew O'Hara (paternal
uncle) Pierre Robillard (maternal grandfather) Solange Prudhomme Robillard (maternal grandmother) Katie Scarlett O'Hara (paternal grandmother) Will Benteen
(brother - in - law) Unnamed Benteen (niece or nephew, via Suellen and Will) Melanie Hamilton (sister - in - law) Beau Wilkes (nephew) Religion Roman
Catholicism Nationality Confederate, American
</item 4>

<item 5>
Gone with the Wind (film)
Gone with the Wind Theatrical pre-release poster Directed by Victor Fleming Produced by David O. Selznick Screenplay by Sidney Howard Based on Gone with the
Wind by Margaret Mitchell Starring Clark Gable Vivien Leigh Leslie Howard Olivia de Havilland Music by Max Steiner Cinematography Ernest Haller Edited by Hal C.
Kern James E. Newcom Production companies Selznick International Pictures Metro - Goldwyn - Mayer Distributed by Loew's Inc. Release date December 15, 1939
(1939 - 12 - 15) (Atlanta premiere) Running time 221 minutes 234 -- 238 minutes (with overture, intermission, entr'acte, and exit music) Country United States
Language English Budget $3.85 million Box office > $390 million
</item 5>

<item 6>
Gone with the Wind (film)
Gone with the Wind is a 1939 American epic historical romance film adapted from Margaret Mitchell's 1936 novel of the same name. The film was produced by David
O. Selznick of Selznick International Pictures and directed by Victor Fleming. Set in the American South against the backdrop of the American Civil War and
Reconstruction era, the film tells the story of Scarlett O'Hara, the strong - willed daughter of a Georgia plantation owner, from her romantic pursuit of Ashley
Wilkes, who is married to his cousin, Melanie Hamilton, to her marriage to Rhett Butler. The leading roles are portrayed by Vivien Leigh (Scarlett), Clark Gable
(Rhett), Leslie Howard (Ashley), and Olivia de Havilland (Melanie).
</item 6>

<item 7>
Vivien Leigh
Vivien Leigh (born Vivian Mary Hartley, and also known as Lady Olivier after 1947; 5 November 1913 -- 8 July 1967) was an English stage and film actress. She
won two Academy Awards for Best Actress for her iconic performances as Scarlett O'Hara in Gone with the Wind (1939) and Blanche DuBois in the film version of A
Streetcar Named Desire (1951), a role she had also played on stage in London's West End in 1949. She also won a Tony Award for her work in the Broadway musical
version of Tovarich (1963).
</item 7>

<item 8>
Ashley Wilkes
Ashley is the man with whom Scarlett O'Hara is obsessed. Gentlemanly yet indecisive, he loves Scarlett, but finds he has more in common with Melanie, his
distant cousin and later his wife. However, he is tormented by his attraction to Scarlett. Unfortunately for him and Scarlett, his failure to deal with his true
feelings for her ruins any chance she has for real happiness with Rhett Butler. Ashley is a complicated character. He is not sympathetic to the cause of the
North. However, he is n't an ardent Confederate patriot, either. What Ashley loves about the South is the serene, peaceful life that he and his dear ones know
at Twelve Oaks and similar plantations. At one point (following the war) he comments to Scarlett that ``had the war not come he would have spent his life
happily buried at Twelve Oaks. ''
</item 8>

<item 9>
Gone with the Wind (film)
Gone with the Wind is a 1939 American epic historical romance film, adapted from Margaret Mitchell's 1936 novel of the same name. The film was produced by David
O. Selznick of Selznick International Pictures and directed by Victor Fleming. Set in the American South against the backdrop of the American Civil War and the
Reconstruction era, the film tells the story of Scarlett O'Hara, the strong - willed daughter of a Georgia plantation owner. It follows her romantic pursuit of
Ashley Wilkes, who is married to his cousin, Melanie Hamilton, and her subsequent marriage to Rhett Butler. The leading roles are played by Vivien Leigh
(Scarlett), Clark Gable (Rhett), Leslie Howard (Ashley), and Olivia de Havilland (Melanie).
</item 9>

<item 10>
Scarlett O'Hara
Rhett Butler, a wealthy older bachelor and a society pariah, overhears Scarlett express her love to Ashley during a barbecue at Twelve Oaks, the Wilkes' estate.
Rhett admires Scarlett's willfulness and her departure from accepted propriety as well as her beauty. He pursues Scarlett, but is aware of her impetuousness,
childish spite, and her fixation on Ashley. He assists Scarlett in defiance of proper Victorian mourning customs when her husband, Charles Hamilton, dies in a
training camp, and Rhett encourages her hoydenish behavior (by antebellum custom) in Atlanta society. Scarlett, privately chafing from the strict rules of
polite society, finds friendship with Rhett liberating.
</item 10>
=== END ITEM id=1d7dbfb210e59c4a ===
