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

=== ITEM id=6ebb2cb61b337533 ===
Gold sentences and facts:
Sentence 0: The 2012 US Open Men's Singles final was the championship tennis match of the Men's Singles tournament at the 2012 US Open. In the final, Andy Murray defeated defending champion Novak Djokovic 7 -- 6, 7 -- 5, 2 -- 6, 3 -- 6, 6 -- 2 to win the match. It was the equal - longest US Open men's final in history, lasting 4 hours and 54 minutes (equalling the 1988 US Open final played by Ivan Lendl and Mats Wilander), and the equal second - longest men's final in the Open era, only behind the 2012 Australian Open final. By winning the 2012 US Open, Murray became the first British man since Fred Perry in 1936 to win a Grand Slam singles title, and the first British man in the Open Era to do so. The match is a significant part of the rivalry between the two players. This match also marked a milestone for Murray, as it was his 100th match win at a grand slam tournament.
  Fact 0.0: The 2012 US Open Men's Singles final was the championship tennis match of the Men's Singles tournament at the 2012 US Open.
  Fact 0.1: In the final, Andy Murray defeated defending champion Novak Djokovic 7–6, 7–5, 2–6, 3–6, 6–2 to win the match.
  Fact 0.2: The final was the equal-longest US Open men's final in history, lasting 4 hours and 54 minutes.
  Fact 0.3: The final equalled the 1988 US Open final played by Ivan Lendl and Mats Wilander in length.
  Fact 0.4: The final was the equal second-longest men's final in the Open era, behind only the 2012 Australian Open final.
  Fact 0.5: By winning the 2012 US Open, Murray became the first British man since Fred Perry in 1936 to win a Grand Slam singles title.
  Fact 0.6: Murray was the first British man in the Open Era to win a Grand Slam singles title.
  Fact 0.7: The match is a significant part of the rivalry between the two players.
  Fact 0.8: The match was Murray's 100th match win at a grand slam tournament.
Sentence 1: Andy Murray and Jamie Murray were the defending champions but decided to participate at Basel instead. The brothers Bob and Mike Bryan became the new champions, defeating Eric Butorac and Jean-Julien Rojer in the final.
  Fact 1.0: Andy Murray and Jamie Murray were the defending champions in men's doubles but decided to participate at Basel instead.
  Fact 1.1: Bob and Mike Bryan became the new champions.
  Fact 1.2: Bob and Mike Bryan defeated Eric Butorac and Jean-Julien Rojer in the final.

Retrieved items:
<item 1>
Zsuzsa Körmöczy
Zsuzsa Körmöczy (25 August 1924 – 16 September 2006) was a female tennis player from Hungary. She reached a career high of World No. 2 in women's tennis, and
won the 1958 French Open at the age of 34.
</item 1>

<item 2>
American Idol
Nick Fradiani won the season, defeating Clark Beckham. By winning, Fradiani became the first winner from the Northeast region. Fradiani released "Beautiful
Life" as his coronation single while Beckham released "Champion". Jax, the third place finalist, also released a single called "Forcefield".
</item 2>

<item 3>
Roger Federer
Federer has won a record eight Wimbledon titles, a joint - record six Australian Open titles, a record five consecutive US Open titles, and one French Open
title. He is one of eight men to have captured a career Grand Slam. Federer has reached a record 30 men's singles Grand Slam finals, including 10 in a row from
the 2005 Wimbledon Championships to the 2007 US Open. He reached the semifinals at 23 consecutive Grand Slam tournaments, from the 2004 Wimbledon Championships
through to the 2010 Australian Open. Federer has also won a record six ATP Finals, 27 ATP World Tour Masters 1000 titles, and a record 20 ATP World Tour 500
titles. Given these achievements, many players and analysts consider Federer the greatest tennis player of all time.
</item 3>

<item 4>
United States men's national basketball team
United States 2019 FIBA World Cup FIBA ranking 1 (28 February 2018) Joined FIBA 1934 FIBA zone FIBA Americas National federation USA Basketball Coach Jeff Van
Gundy: FIBA AmeriCup FIBA World Cup Qualifiers Gregg Popovich: FIBA World Cup Olympic Games Nickname (s) Team USA Olympic Games Appearances 18 Medals Gold:
(1936, 1948, 1952, 1956, 1960, 1964, 1968, 1976, 1984, 1992, 1996, 2000, 2008, 2012, 2016) Silver: (1972) Bronze: (1988, 2004) FIBA World Cup Appearances 17
Medals Gold: (1954, 1986, 1994, 2010, 2014) Silver: (1950, 1959, 1982) Bronze: (1974, 1990, 1998,
</item 4>

<item 5>
John Phan
Bon "John" Phan (born October 10, 1974 in Da Nang, Vietnam) is a Vietnamese-American professional poker player based in Stockton, California who is a two time
World Series of Poker bracelet winner and is a winner and four time final tablist of World Poker Tour Championships.
</item 5>

<item 6>
J. P. Hayes
Hayes was born and raised in Appleton, Wisconsin. He attended the University of Texas at El Paso, where he was a member of the golf team. He majored in
marketing and graduated in 1988. In 1989, he turned professional.
</item 6>

<item 7>
LeBron James
2010, 2012, 2013) 14 × NBA All - Star (2005 -- 2018) 3 × NBA All - Star Game MVP (2006, 2008, 2018) 12 × All - NBA First Team (2006, 2008 -- 2018) 2 × All - NBA
Second Team (2005, 2007) 5 × NBA All - Defensive First Team (2009 -- 2013) NBA All - Defensive Second Team (2014) NBA Rookie of the Year (2004) NBA scoring
champion (2008) J. Walter Kennedy Citizenship Award (2017) 2 × AP Athlete of the Year (2013, 2016) 2 × Sports Illustrated Sportsperson of the Year (2012, 2016)
USA Basketball Male Athlete of the Year (2012) 2 × Mr. Basketball USA (2002, 2003) Naismith Prep Player of the Year (2003) McDonald's All - American Game MVP
(2003) 3 × Ohio Mr.
</item 7>

<item 8>
French Open
The French Open (French: Championnats Internationaux de France de Tennis), also called Roland - Garros (French: (ʁɔlɑ̃ ɡaʁos)), is a major tennis tournament
held over two weeks between late May and early June at the Stade Roland - Garros in Paris, France. The venue is named after the French aviator Roland Garros. It
is the premier clay court tennis championship event in the world and the second of four annual Grand Slam tournaments, the other three being the Australian
Open, Wimbledon and the US Open. The French Open is currently the only Grand Slam event held on clay, and it is the zenith of the spring clay court season.
Because of the seven rounds needed for a championship, the slow - playing surface and the best - of - five - set men's singles matches (without a tiebreak in
the final set), the event is widely considered to be the most physically demanding tennis tournament in the world.
</item 8>

<item 9>
2017 French Open – Men's Singles
Men's Singles 2017 French Open Champion Rafael Nadal Runner - up Stan Wawrinka Final score 6 -- 2, 6 -- 3, 6 -- 1 Details Draw 128 (16 Q / 8 WC) Seeds 32 Events
Singles men women boys girls Doubles men women mixed boys girls Legends − 45 45 + women WC Singles men women WC Doubles men women ← 2016 French Open 2018 →
</item 9>

<item 10>
American Idol
Phillips became the winner, beating Sanchez. Prior to the announcement of the winner, season five finalist Ace Young proposed marriage to season three runner-up
Diana DeGarmo on stage – which she accepted.
</item 10>

<item 11>
Graham Oberlin-Brown
Graham Oberlin-Brown (born 8 February 1988) is a New Zealand rower. In 2006 (aged 18) along with Peter Taylor he became the Under 23 World Champion in the men's
lightweight double sculls, and in doing so set a new world under 23 best time. In 2008 Oberlin-Brown won his second Under 23 World Championship in the men's
lightweight single (aged 20). At the 2010 World Rowing Championships, he won a silver medal in the lightweight men's pair partnering with James Lassche.
Oberlin-Brown represented New Zealand in rowing from 2006 to 2012.
</item 11>

<item 12>
Barney Stinson
Barney has three half - siblings: James (played by Wayne Brady), from his mother's side, a gay African American who is married to a man, with whom he has an
adopted son and daughter (as revealed in the season seven episode ``The Rebound Girl ''); Carly (played by Ashley Benson), a university student from his
father's side with whom Ted has a one - night stand in`` Ring Up!'', and Jerome Jr. (JJ), from his father's side, who is 11. He also has a female cousin named
Leslie, with whom he accidentally grinds in a nightclub, as seen in the episode ``Okay Awesome ''.
</item 12>

<item 13>
Phillip Buffington
Phillip Buffington (born December 27, 1986) is an American soccer player who has played for Mississippi Brilla, Dandaloo Lions FC, and Harrisburg City Islanders
professionally. He currently coaching at Jackson Academy in Mississippi. He is the older brother of infamous Liverpool fan, Will Buffington.
</item 13>

<item 14>
1990 US Open (tennis)
The 1990 US Open was a tennis tournament played on outdoor hard courts at the USTA National Tennis Center in New York City in the United States. It was the
110th edition of the US Open and was held from August 27 to September 9, 1990.
</item 14>

<item 15>
2018 French Open – Men's Singles
Men's Singles 2018 French Open Champion Rafael Nadal Runner - up Dominic Thiem Final score 6 -- 4, 6 -- 3, 6 -- 2 Details Draw 128 (16 Q / 8 WC) Seeds 32 Events
Singles men women boys girls Doubles men women mixed boys girls Legends − 45 45 + women WC Singles men women WC Doubles men women ← 2017 French Open 2019 →
</item 15>

<item 16>
New York City
The annual United States Open Tennis Championships is one of the world's four Grand Slam tennis tournaments and is held at the National Tennis Center in
Flushing Meadows-Corona Park, Queens. The New York Marathon is one of the world's largest, and the 2004–2006 events hold the top three places in the marathons
with the largest number of finishers, including 37,866 finishers in 2006. The Millrose Games is an annual track and field meet whose featured event is the
Wanamaker Mile. Boxing is also a prominent part of the city's sporting scene, with events like the Amateur Boxing Golden Gloves being held at Madison Square
Garden each year. The city is also considered the host of the Belmont Stakes, the last, longest and oldest of horse racing's Triple Crown races, held just over
the city's border at Belmont Park on the first or second Sunday of June. The city also hosted the 1932 U.S. Open golf tournament and the 1930 and 1939 PGA
Championships, and has been host city for both events several times, most notably for nearby Winged Foot Golf Club.
</item 16>

<item 17>
The Championships, Wimbledon
In 1884, the club added Ladies' Singles and Gentlemen's Doubles competitions. Ladies' Doubles and Mixed Doubles events were added in 1913. Until 1922, the
reigning champion had to play only in the final, against whomever had won through to challenge him/her. As with the other three Major or Grand Slam events,
Wimbledon was contested by top-ranked amateur players; professional players were prohibited from participating. This changed with the advent of the open era in
1968. No British man won the singles event at Wimbledon between Fred Perry in 1936 and Andy Murray in 2013, while no British woman has won since Virginia Wade
in 1977, although Annabel Croft and Laura Robson won the Girls' Championship in 1984 and 2008 respectively. The Championship was first televised in 1937.
</item 17>

<item 18>
United States men's national soccer team
In the 2009 Confederations Cup, they eliminated top - ranked Spain in the semi-finals before losing to Brazil in the final, their only appearance in a final.
The team failed to qualify for the 2018 World Cup, having been eliminated in continental qualifying, ending the streak of consecutive World Cups at seven.
</item 18>

<item 19>
My Dad Is Better than Your Dad
My Dad Is Better than Your Dad was a reality sports TV show on NBC that premiered on February 18, 2008. The show was produced by Mark Burnett, producer of other
shows like "Survivor", "The Apprentice", and "Are You Smarter Than a 5th Grader?", and was hosted by actor Dan Cortese. Four teams of children and their fathers
competed in each episode, with the winning team having the chance to win up to $50,000.
</item 19>

<item 20>
Curtis Granderson
Curtis Granderson Granderson with the Toronto Blue Jays in 2018 Toronto Blue Jays -- No. 18 Outfielder Born: (1981 - 03 - 16) March 16, 1981 (age 37) Blue
Island, Illinois Bats: Left Throws: Right MLB debut September 13, 2004, for the Detroit Tigers MLB statistics (through July 7, 2018) Batting average. 252 Hits
1,711 Home runs 328 Runs batted in 893 Runs 1,145 Stolen bases 152 Teams Detroit Tigers (2004 -- 2009) New York Yankees (2010 -- 2013) New York Mets (2014 --
2017) Los Angeles Dodgers (2017) Toronto Blue Jays (2018 -- present) Career highlights and awards 3 × All - Star (2009, 2011, 2012) Silver Slugger Award (2011)
AL RBI leader (2011) Roberto Clemente Award (2016) 2 × Marvin Miller Man of the Year Award (2009, 2016)
</item 20>

<item 21>
United States men's national basketball team
1982) Bronze: (1974, 1990, 1998, 2006) FIBA AmeriCup Appearances 9 Medals Gold: (1992, 1993, 1997, 1999, 2003, 2007, 2017) Silver: (1989) Uniforms Home
Alternate Away First international United States 2 -- 0 Spain (forfeit) Berlin, Germany -- August 7, 1936 Biggest win United States 156 -- 73 Nigeria London,
United Kingdom -- August 2, 2012 Biggest defeat United States 37 -- 62 Soviet Union Santiago, Chile -- January 28, 1959
</item 21>

<item 22>
Jamie Gold
Jamie M. Gold (born August 25, 1969) is an American television producer, a talent agent, and poker player, based in Malibu, California. He is known for winning
the 2006 World Series of Poker (WSOP) Main Event and currently divides his time between his activities as president of production for the entertainment company,
Buzznation and poker competition, primarily major tournaments. His 2006 WSOP victory is the fourth largest single payout in poker tournament history.
</item 22>

<item 23>
2016 Wimbledon Championships
Novak Djokovic was the two - time defending champion in the Gentlemen's Singles, but he lost in the third round to Sam Querrey, ending a 30 - match winning
streak in Grand Slams and Djokovic's hopes of becoming the first man to achieve the golden calendar slam. The Gentlemen's Singles title was won by Andy Murray.
Serena Williams successfully defended her Ladies' Singles title and equaled Steffi Graf's Open Era record of 22 major singles titles.
</item 23>

<item 24>
2015 Wimbledon Championships
The 2015 Wimbledon Championships was a Grand Slam tennis tournament which took place at the All England Lawn Tennis and Croquet Club in Wimbledon, London,
United Kingdom, from 29 June to 12 July 2015.
</item 24>

<item 25>
Joseph Crockett
Joseph "Joe" William Crockett (February 16, 1905 – July 11, 2001) was an American sport shooter who competed in the 1924 Summer Olympics.
</item 25>

<item 26>
Table tennis at the 2012 Summer Olympics – Men's singles
The men's singles table tennis event was part of the table tennis programme at the 2012 Summer Olympics in London. The event took place from Saturday 28 July to
Thursday 2 August 2012 at ExCeL London. The tournament was a single elimination tournament with a third place playoff played between the two losing
semi-finalists. In the 2008 event all three medals were won by Chinese athletes with Ma Lin taking gold.
</item 26>

<item 27>
Adeyemo Fatai
Adeyemo Fatai is a male former table tennis player from Nigeria. From 1985 to 1994 he won several medals in singles, doubles, and team events in the African
Table Tennis Championships. He competed in men's doubles at the 1988 Summer Olympics.
</item 27>

<item 28>
Ulises Solís
José Ulises Solís Perez (born August 28, 1981 in Guadalajara, Jalisco, Mexico) is a Mexican professional boxer and is the current IBF light Flyweight champion.
He recently got into a street fight with light middleweight champ Saul Alvarez and had his jaw broken. He plans on pressing charges against Alvarez. His brother
also is current WBA Super Featherweight Champion Jorge Solís.
</item 28>

<item 29>
List of How I Met Your Mother characters
Played by Wayne Brady, James is Barney's gay African - American half - brother; they are very alike and act as each other's ``wingmen ''. This changes when
James meets Tom, his future husband. Barney tries to stop his brother from marrying but changes his mind when he learns that they are adopting a baby. James
marries Tom and they have a son named Eli. In the season 6 episode`` Cleaning House,'' James finds out his father is Sam Gibbs after he and Barney discover an
unsent letter that their mother Loretta addressed to him. At the end of ``The Rebound Girl '', it is revealed that James and Tom have adopted an infant daughter
named Sadie. In`` Coming Back'', James announces that he is getting a divorce after Tom discovered him cheating. Robin wins James' wedding ring in ``The Poker
Game ''and refuses to give it back because James has been saying that she and Barney should not get married. Barney initially stands by his brother, but then
realizes that James' selfishness is what caused his own marriage to fail.
</item 29>

<item 30>
Buster Posey
308 Hits 1,160 Home runs 128 Runs batted in 594 Teams San Francisco Giants (2009 -- present) Career highlights and awards 5 × All - Star (2012, 2013, 2015 --
2017) 3 × World Series champion (2010, 2012, 2014) NL MVP (2012) NL Rookie of the Year (2010) 3 × Silver Slugger Award (2012, 2014, 2015) Gold Glove Award
(2016) NL Hank Aaron Award (2012) NL Comeback Player of the Year (2012) NL batting champion (2012) Golden Spikes Award (2008) Dick Howser Trophy (2008) Medals
(hide) Men's baseball Representing United States World Baseball Classic 2017 Los Angeles Team
</item 30>

<item 31>
United States men's national soccer team
The United States men's national soccer team is controlled by the United States Soccer Federation and competes in the Confederation of North, Central American
and Caribbean Association Football. The team has appeared in ten FIFA World Cups, including the first in 1930, where they reached the semi-finals. The U.S.
participated in the 1934 and 1950 World Cups, winning 1 -- 0 against England in the latter. After 1950, the U.S. did not qualify for the World Cup until 1990.
The U.S. hosted the 1994 World Cup, where they lost to Brazil in the round of sixteen. They qualified for five more consecutive World Cups after 1990 (for a
total of seven straight appearances, a feat shared with only seven other nations), becoming one of the tournament's regular competitors and often advancing to
the knockout stage. The U.S. reached the quarter - finals of the 2002 World Cup, where they lost to Germany.
</item 31>

<item 32>
1999 Wimbledon Championships – Men's Singles
Pete Sampras successfully defended his title, defeating Andre Agassi in the final, 6–3, 6–4, 7–5 to win the Gentlemen's Singles tennis title at the 1999
Wimbledon Championships. With this win, his sixth at Wimbledon, Sampras broke Björn Borg's then open era record of five Wimbledon titles, and equalled Roy
Emerson's then record of twelve Grand Slam titles. Sampras' victory over Agassi in the final is often cited as one of the greatest performances in a Wimbledon
final. However, despite his victory, Sampras lost his No. 1 ranking when the ATP rankings were updated a day later to Agassi, who in addition to his run to the
Wimbledon Final, had recently won the 1999 French Open.
</item 32>

<item 33>
Alex Partridge
Alex Partridge (born 25 January 1981 in San Francisco) is a British rower, and an Olympic silver and bronze medallist.
</item 33>

<item 34>
Mahmoud Karim
Mahmoud el Karim (1916–1999) was a squash player from Egypt. He won the British Open men's title four consecutive times from 1947–1950.
</item 34>

<item 35>
2018 US Open – Men's Singles
Men's Singles 2018 US Open Champion Novak Djokovic Runner - up Juan Martín del Potro Final score 6 -- 3, 7 -- 6, 6 -- 3 Details Draw 128 (16 Q / 8 WC) Seeds 32
Events Singles men women boys girls Doubles men women mixed boys girls Legends men women mixed WC Singles men women quad WC Doubles men women quad ← 2017 US
Open 2019 →
</item 35>

<item 36>
2011 Family Circle Cup – Doubles
Mirza and Vesnina reached the final, where they won against the American pair of Bethanie Mattek-Sands and Meghann Shaughnessy 6–4, 6–4.
</item 36>

<item 37>
The Championships, Wimbledon
In 1884, the club added Ladies' Singles and Gentlemen's Doubles competitions. Ladies' Doubles and Mixed Doubles events were added in 1913. Until 1922, the
reigning champion had to play only in the final, against whomever had won through to challenge him / her. As with the other three Major or Grand Slam events,
Wimbledon was contested by top - ranked amateur players, professional players were prohibited from participating. This changed with the advent of the open era
in 1968. No British man won the singles event at Wimbledon between Fred Perry in 1936 and Andy Murray in 2013, while no British woman has won since Virginia
Wade in 1977, although Annabel Croft and Laura Robson won the Girls' Championship in 1984 and 2008 respectively. The Championship was first televised in 1937.
</item 37>

<item 38>
Adam Dell
Adam R. Dell (born January 14, 1970) is an American venture capitalist and is the brother of Michael Dell, the founder of computer manufacturing company Dell
Inc.
</item 38>

<item 39>
2011 Wimbledon Championships
The 2011 Wimbledon Championships was a tennis tournament played on grass courts at the All England Lawn Tennis and Croquet Club in Wimbledon, London in England.
It was the 125th edition of the Wimbledon Championships and were held from 20 June to 3 July 2011. It was the third Grand Slam tennis event of the year and was
part of the ATP World Tour, the WTA Tour, the ITF Junior Tour and the NEC Tour. The championships were organised by the All England Lawn Tennis and Croquet Club
and the International Tennis Federation.
</item 39>

<item 40>
Vasik Rajlich
Vasik Rajlich (born 1971 in Cleveland, Ohio) is an International Master in chess and the author of Rybka, previously one of the strongest chess playing programs
in the world. Rajlich is a dual Czechoslovakian-American citizen by birth; he was born in the United States of America to Czech parents, at that time graduate
students, but grew up in Prague. He later spent years in the United States as a student, graduating from MIT.
</item 40>

<item 41>
Fed Cup
Fed Cup is the premier international team competition in women's tennis, launched in 1963 to celebrate the 50th anniversary of the International Tennis
Federation (ITF). The competition was known as the Federation Cup until 1995. The Fed Cup is the world's largest annual women's international team sports
competition in terms of the number of nations that compete. The current Fed Cup Chairperson is Katrina Adams.
</item 41>

<item 42>
1971 Swedish Open
The 1971 Swedish Open was a combined men's and women's tennis tournament played on outdoor clay courts held in Båstad, Sweden. The event was classified as a
Group C category tournament and was part of the 1971 Grand Prix circuit. It was the 24th edition of the tournament and was held from 5 July through 11 July
1971. Ilie Năstase and Helga Masthoff won the singles titles.
</item 42>

<item 43>
2018 U.S. Open (golf)
The 2018 United States Open Championship was the 118th U.S. Open, held June 14 -- 17 at Shinnecock Hills Golf Club in Shinnecock Hills, New York, about eighty
miles (130 km) east of New York City on Long Island; it was the fifth time the U.S. Open was held at this course.
</item 43>

<item 44>
2014 FIFA World Cup knockout stage
In a game dominated by the Belgians, but still goalless through the first 90 minutes thanks to U.S. goalkeeper Tim Howard, U.S. striker Chris Wondolowski missed
a great chance in stoppage time from less than five yards out. Thus, the game went to extra time and Belgium took the lead within two minutes. Romelu Lukaku,
who came off the bench at the start of extra time, crossed from the right into the penalty area, Matt Besler failed to clear the ball, and Kevin De Bruyne shot
low into the far corner from the right of the penalty area. Near the end of extra time first half, De Bruyne's through ball from the right set up Lukaku to
extend the lead with a left footed shot to the net. The United States pulled one back early in extra time second half, when substitute Julian Green volleyed in
Michael Bradley's lobbed pass with his right foot from near the penalty spot. Minutes later, the U.S.
</item 44>

<item 45>
LeBron James
2008, 2018) 11 × All - NBA First Team (2006, 2008 -- 2017) 2 × All - NBA Second Team (2005, 2007) 5 × NBA All - Defensive First Team (2009 -- 2013) NBA All -
Defensive Second Team (2014) NBA Rookie of the Year (2004) NBA All - Rookie First Team (2004) NBA scoring champion (2008) J. Walter Kennedy Citizenship Award
(2017) 2 × AP Athlete of the Year (2013, 2016) 2 × Sports Illustrated Sportsperson of the Year (2012, 2016) USA Basketball Male Athlete of the Year (2012) 2 ×
Mr. Basketball USA (2002, 2003) Naismith Prep Player of the Year (2003) McDonald's All - American Game MVP (2003) 3 × Ohio Mr.
</item 45>

<item 46>
British Masters
The event returned in 2015, being played at Woburn and hosted by golfer Ian Poulter. The 2016 edition was played at The Grove and hosted by Luke Donald. The
2017 tournament was played at Close House Golf Club and hosted by Lee Westwood. The 2018 tournament was played at Walton Heath Golf Club and hosted by Justin
Rose.
</item 46>

<item 47>
1993 US Open – Men's Doubles
The Men's Doubles tournament at the 1993 US Open was held from August 30 to September 12, 1993, on the outdoor hard courts at the USTA National Tennis Center in
New York City, United States. Ken Flach and Rick Leach won the title, defeating Karel Nováček and Martin Damm in the final.
</item 47>

<item 48>
2017 Wimbledon Championships – Men's Singles
Roger Federer achieved his record eighth Wimbledon and 19th Grand Slam men's singles title, defeating Marin Čilić in the final, 6 -- 3, 6 -- 1, 6 -- 4. Federer
thus became the only male player to win the Wimbledon singles title eight times, as well as only the second man in the Open era, after Björn Borg in 1976, to
win Wimbledon without losing a set. This was Federer's 70th appearance at a Grand Slam, tying the record for male players and a record - breaking 11th men's
singles final at the same Grand Slam tournament. In addition, by virtue of his third - round win over Mischa Zverev, Federer won his 317th Grand Slam singles
match, surpassing Serena Williams' record of 316 match wins and giving him the all - time record for the most Grand Slam singles wins by any player, male or
female. The tournament marked the fifth time that Nadal and Federer won the French Open and Wimbledon respectively in the same year.
</item 48>

<item 49>
2015 Wimbledon Championships
Serena Williams won her sixth Wimbledon and 21st major title, defeating first - time finalist Garbiñe Muguruza in the final, 6 -- 4, 6 -- 4. She also achieved
her second non-calendar year Grand Slam after winning the 2014 US Open, 2015 Australian Open and 2015 French Open. With this win, Williams also became the
oldest woman to win a Grand Slam singles title in the Open Era at 33 years and 289 days old by 26 days, beating Martina Navratilova, who won the 1990 Wimbledon
Championships at 33 years and 263 days old.
</item 49>

<item 50>
1995 Open 13
The 1995 Open 13 was a men's Association of Tennis Professionals tennis tournament held in Marseille, France and played on indoor carpet courts. The event was
part of the World Series of the 1995 ATP Tour. It was the third edition of the tournament and was held from 6 February to 13 February 1995. Boris Becker won the
singles title.
</item 50>

<item 51>
List of men's major championships winning golfers
Jack Nicklaus has won the most majors; he won 18 during his career. Second on the list is Tiger Woods, who has won 14 majors to date; his most recent major
victory was at the 2008 U.S. Open. Walter Hagen is third with 11 majors; he and Nicklaus have both won the most PGA Championships with five. Nicklaus also holds
the record for the most victories in the Masters, winning the competition six times. Nicklaus also shares the record for the most U.S. Open victories with
Willie Anderson, Bobby Jones and Ben Hogan, each winning this competition four times. Harry Vardon holds the record for the most Open Championship victories,
winning six times during his career. Nicklaus, Woods, Hogan, Gary Player and Gene Sarazen are the only golfers to have won all four of the majors during their
career, thus achieving the so - called career slam.
</item 51>

<item 52>
Jacoby Ellsbury
Jacoby Ellsbury Ellsbury with the Yankees in 2014 New York Yankees -- No. 22 Center fielder Born: (1983 - 09 - 11) September 11, 1983 (age 34) Madras, Oregon
Bats: Left Throws: Left MLB debut June 30, 2007, for the Boston Red Sox MLB statistics (through 2017 season) Batting average. 284 Home runs 104 Runs batted in
512 Stolen bases 343 Teams Boston Red Sox (2007 -- 2013) New York Yankees (2014 -- 2017) Career highlights and awards 2 × World Series champion (2007, 2013) All
- Star (2011) Gold Glove Award (2011) Silver Slugger Award (2011) AL Comeback Player of the Year (2011) 3 × AL stolen base leader (2008, 2009, 2013) 30 -- 30
club (2011)
</item 52>

<item 53>
Andy Roddick
In 2015, Roddick played for the Austin Aces in World Team Tennis. This was his eighth season in World Team Tennis and the fifth team for which he has played. He
was also the 2015 Champion of the QQQ Champions Series; a feat that he repeated again in 2017.
</item 53>

<item 54>
Aroldis Chapman
Aroldis Chapman Chapman pitching for the New York Yankees in 2016 New York Yankees -- No. 54 Relief pitcher Born: (1988 - 02 - 28) February 28, 1988 (age 30)
Holguín Province, Cuba Bats: Left Throws: Left MLB debut August 31, 2010, for the Cincinnati Reds MLB statistics (through August 14, 2018) Win -- loss record 30
-- 24 Earned run average 2.20 Strikeouts 789 Saves 235 WHIP 1.01 Teams Cincinnati Reds (2010 -- 2015) New York Yankees (2016) Chicago Cubs (2016) New York
Yankees (2017 -- present) Career highlights and awards 5 × All - Star (2012 -- 2015, 2018) World Series champion (2016) MLB records Fastest pitch in MLB history
-- 105.1 miles per hour (169.1 km / h) Fastest MLB pitcher to reach 500 strikeouts Medals (hide) Men's Baseball Representing Cuba Pan American Games 2007 Rio de
Janeiro Team Baseball World Cup 2007 Taipei Team
</item 54>

<item 55>
2018 U.S. Open (golf)
2018 U.S. Open Tournament information Dates June 14 -- 17, 2018 Location Shinnecock Hills, New York Course (s) Shinnecock Hills Golf Club Organized by USGA Tour
(s) PGA Tour European Tour Japan Golf Tour Statistics Par 70 Length 7,440 yards (6,800 m) Field 156 players, 67 after cut Cut 148 (+ 8) Prize fund $12,000,000
€10,244,150 Winner's share $2,160,000 €1,843,947 Champion Brooks Koepka 281 (+ 1) ← 2017 2019 →
</item 55>

<item 56>
2012 US Open – Men's singles final
The 2012 US Open Men's Singles final was the championship tennis match of the Men's Singles tournament at the 2012 US Open. In the final, Andy Murray defeated
defending champion Novak Djokovic 7 -- 6, 7 -- 5, 2 -- 6, 3 -- 6, 6 -- 2 to win the match. It was the equal - longest US Open men's final in history, lasting 4
hours and 54 minutes (equalling the 1988 US Open final played by Ivan Lendl and Mats Wilander), and the equal second - longest men's final in the Open era, only
behind the 2012 Australian Open final. By winning the 2012 US Open, Murray became the first British man since Fred Perry in 1936 to win a Grand Slam singles
title, and the first British man in the Open Era to do so. The match is a significant part of the rivalry between the two players. This match also marked a
milestone for Murray, as it was his 100th match win at a grand slam tournament.
</item 56>

<item 57>
Anton Julen
Anton Julen (20 February 1898 – August 1982) was a cross country skier from Zermatt, Switzerland who competed in military patrol at the first winter Olympics in
Chamonix in 1924. The Swiss team, which consisted of Alfred Aufdenblatten, Alfons Julen, Anton Julen and Denis Vaucher, finished first in the competition. He
was brother of Alfons Julen, and cousin of the Olympians Oswald Julen (Nordic combined) and Simon Julen (cross country skiing).
</item 57>

<item 58>
2017 Open Championship
2017 Open Championship Tournament information Dates 20 -- 23 July 2017 Location Southport, England Course (s) Royal Birkdale Golf Club Organized by The R&A Tour
(s) European Tour PGA Tour Japan Golf Tour Statistics Par 70 Length 7,156 yards (6,543 m) Field 156 players, 77 after cut Cut 145 (+ 5) Prize fund US
$10,250,000 €8,935,572 £7,890,000 (est.) Winner's share $1,845,000 €1,608,403 £1,420,000 (est.) Champion Jordan Spieth 268 (− 12) ← 2016 2018 →
</item 58>

<item 59>
Shawn Swords
Jeffrey Shawn Swords (born December 27, 1973 in Ottawa, Ontario) is a Canadian basketball player. He played for Canada at the 2000 Summer Olympics.
</item 59>

<item 60>
Pedro Ferrero
Pedro Ferrero (born 21 March 1939) is a sailor from Argentina. Ferrero represented his country at the 1972 Summer Olympics in Kiel. Ferrero took 22nd place in
the Soling with Ricardo Boneo as helmsman and Héctor Campos as fellow crew member. Ferrero second appearance was during the 1976 Summer Olympics in Kingston.
Ferrero took 20th place in the Soling as helmsman with Andrés Robinson and Jorge Rão as fellow crew members. In the 1984 Summer Olympics in Long Beach,
California, Ferrero took 13th place in the Soling as helmsman with Alberto Llorens and Carlos Sanguinetti as fellow crew members. Ferrero his final Olympic
appearance came at the 1988 Summer Olympics in Pusan, Ferrero took 9th place in the Soling with Santiago Lange as helmsman and Raúl Lena as fellow crew member.
</item 60>

<item 61>
2018 Australian Open – Men's Singles
Men's Singles 2018 Australian Open Champion Roger Federer Runner - up Marin Čilić Final score 6 -- 2, 6 -- 7, 6 -- 3, 3 -- 6, 6 -- 1 Details Draw 128 (16 Q / 8
WC) Seeds 32 Events Singles men women boys girls Doubles men women mixed boys girls Legends men women mixed WC Singles men women quad WC Doubles men women quad
← 2017 Australian Open 2019 →
</item 61>

<item 62>
Tseng Chia-min
Tseng Chia-min (; born May 7, 1983 in Taiwan) is a former Taiwanese professional baseball player who had played for Brother Elephants of Chinese Professional
Baseball League (CPBL). His cousin, Chen Chih-yuan(陳致遠), is also former professional baseball player.
</item 62>

<item 63>
1992 BMW Open
The 1992 BMW Open was an Association of Tennis Professionals men's tennis tournament held in Munich, Germany. It was the 76th edition of the edition of the
tournament and was held from 27 April through 4 May 1992. Magnus Larsson won the singles title.
</item 63>

<item 64>
2017 Australian Open – Men's Singles
Men's Singles 2017 Australian Open Champion Roger Federer Runner - up Rafael Nadal Final score 6 -- 4, 3 -- 6, 6 -- 1, 3 -- 6, 6 -- 3 Details Draw 128 (16 Q / 8
WC) Seeds 32 Events Singles men women boys girls Doubles men women mixed boys girls Legends men women mixed WC Singles men women quad WC Doubles men women quad
← 2016 Australian Open 2018 →
</item 64>

<item 65>
US Open (tennis)
In 1978 the tournament moved from the West Side Tennis Club, Forest Hills, Queens to the larger USTA National Tennis Center in Flushing Meadows, Queens, three
miles to the north. In the process, the tournament switched the court surface from clay, used in the last three years at Forest Hills, to hard courts. Jimmy
Connors is the only individual to have won US Open singles titles on all three surfaces (grass, clay, hardcourt), while Chris Evert is the only woman to win on
two surfaces (clay, hardcourt). The US Open is the only Grand Slam tournament that has been played every year since its inception. During the 2006 US Open, the
complex was renamed the USTA Billie Jean King National Tennis Center in honor of four - time tournament champion and women's tennis pioneer Billie Jean King.
</item 65>

<item 66>
2011 Valencia Open 500 – Doubles
Andy Murray and Jamie Murray were the defending champions but decided to participate at Basel instead. The brothers Bob and Mike Bryan became the new champions,
defeating Eric Butorac and Jean-Julien Rojer in the final.
</item 66>

<item 67>
2018 Indianapolis 500
On a restart on 194, Oriol Servià, Stefan Wilson, and Jack Harvey were all attempting to stretch their fuel to the finish, gambling on a late caution, and a
possible surprise victory. However, with four laps to go, both Wilson and Harvey were forced to pit for fuel, as was Servià a lap later. Will Power took the
lead and cruised to victory, having led 59 laps. Polesitter Ed Carpenter led 65 laps and finished second, his best - career Indy finish. 2016 winner Alexander
Rossi had an outstanding charge from 32nd to 4th, leading one lap during the race. Power became the first driver to win both the IndyCar Grand Prix and the
Indianapolis 500, as well as the first driver to sweep both in the same year.
</item 67>

<item 68>
Australian Open
The Australian Open is a tennis tournament held annually over the last fortnight of January in Melbourne, Australia. First held in 1905, the tournament is
chronologically the first of the four Grand Slam tennis events of the year -- the other three being the French Open, Wimbledon and the US Open. It features
men's and women's singles; men's, women's and mixed doubles and junior's championships; as well as wheelchair, legends and exhibition events. Prior to 1988 the
tournament had been played on grass courts, but since then two types of hardcourt surfaces have been used at Melbourne Park -- green coloured Rebound Ace up to
2007 and, afterwards, blue Plexicushion.
</item 68>

<item 69>
2018 Wimbledon Championships
000,000 Surface Grass Location Church Road SW19, Wimbledon, London, United Kingdom Venue All England Lawn Tennis and Croquet Club Champions Men's Singles Novak
Djokovic Women's Singles Angelique Kerber Men's Doubles Mike Bryan / Jack Sock Women's Doubles Barbora Krejčíková / Kateřina Siniaková Mixed Doubles Alexander
Peya / Nicole Melichar Boys' Singles Tseng Chun - hsin Girls' Singles Iga Świątek Boys' Doubles Yankı Erel / Otto Virtanen Girls' Doubles Wang Xinyu / Wang Xiyu
Gentlemen's Invitation Doubles Tommy Haas / Mark Philippoussis Ladies' Invitation Doubles Kim Clijsters / Rennae Stubbs Senior Gentlemen's Invitation Doubles
Jonas Björkman / Todd Woodbridge Wheelchair Men's Singles Stefan Olsson Wheelchair Women's Singles Diede de Groot Wheelchair Men's Doubles Alfie Hewett / Gordon
Reid Wheelchair Women's Doubles Diede de Groot / Yui Kamiji Wheelchair Quad Doubles Andrew Lapthorne / David Wagner ← 2017 Wimbledon Championships 2019 →
</item 69>

<item 70>
1972 Federation Cup (tennis)
The 1972 Federation Cup was the tenth edition of the most important competition between national teams in women's tennis. 31 nations participated in the
tournament, which was held at Ellis Park in Johannesburg, South Africa from 20–25 March. South Africa defeated Great Britain in the final, in what was the first
final not featuring United States or Australia, giving South Africa their first title. South Africa became the first team other than United States or Australia
to win the Fed Cup.
</item 70>

<item 71>
Zhu Qinan
Zhu Qinan (; born November 15, 1984 in Wenzhou, Zhejiang) is a male Chinese sport shooter. He won the gold medal at the 2004 Athens Olympics in the Men's 10 m
Air Rifle event and a silver medal at the 2008 Beijing Olympics in the Men's 10 m Air Rifle event. Zhu currently is studying at Zhejiang University.
</item 71>

<item 72>
Josh Anderson (baseball)
Joshua Aaron Anderson (born August 10, 1982) is an American retired Major League Baseball (MLB) outfielder. He played college baseball at Eastern Kentucky
University and was drafted in the 4th round of the 2003 Major League Baseball Draft by the Houston Astros.
</item 72>

<item 73>
Major League Baseball All-Star Game Most Valuable Player Award
and Ken Griffey Jr.), and another were brothers (Roberto Alomar and Sandy Alomar, Jr.). Mike Trout of the Los Angeles Angels of Anaheim became the first player
ever to win the MVP award in back - to - back years in the 86 - year history of the MLB All - Star Game when he accomplished the feat in both 2014 and 2015.
Alex Bregman of the Houston Astros is the most recent MLB All - Star Game MVP, winning the award in 2018. Only six players have won the MVP award in the only
All - Star Game in which they appeared; LaMarr Hoyt, Bo Jackson, J.D. Drew, Melky Cabrera, Eric Hosmer, and Alex Bregman.
</item 73>

<item 74>
2017 French Open – Women's Singles
Women's Singles 2017 French Open Champion Jeļena Ostapenko Runner - up Simona Halep Final score 4 -- 6, 6 -- 4, 6 -- 3 Events Singles men women boys girls
Doubles men women mixed boys girls Legends − 45 45 + women WC Singles men women WC Doubles men women ← 2016 French Open 2018 →
</item 74>

<item 75>
US Open (tennis)
The US Open is held annually, starting on the last Monday in August, and lasting for two weeks into September, with the middle weekend coinciding with the Labor
Day holiday. The main tournament consists of five event championships: men's and women's singles, men's and women's doubles, and mixed doubles, with additional
tournaments for senior, junior, and wheelchair players. Since 1978, the tournament has been played on acrylic hard courts at the USTA Billie Jean King National
Tennis Center in Flushing Meadows -- Corona Park, Queens, New York City. The US Open is owned and organized by the United States Tennis Association (USTA), a
not - for - profit organization. Net proceeds from ticket sales, sponsorships, and television deals are used to promote the development of tennis in the United
States.
</item 75>

<item 76>
Flavio Cipolla
Flavio Cipolla (born 20 October 1983) is a professional tennis player on the ATP Tour from Italy. He reached the second round at the French Open of 2007, where
he lost to Rafael Nadal. He reached the 3rd round of the 2008 US Open. His career high rank is No. 70, achieved on 23 April 2012.
</item 76>

<item 77>
1992 US Open – Women's Doubles
Pam Shriver and Natasha Zvereva were the defending champions but they competed with different partners that year, Shriver with Martina Navratilova and Zvereva
with Gigi Fernández.
</item 77>

<item 78>
Giorgi Chantouria
Giorgi Chantouria (, ; born January 23, 1989) is a former tennis player from Georgia, who played on the ITF Futures tournaments and Davis Cup.
</item 78>

<item 79>
2017 US Open – Women's Singles
Women's Singles 2017 US Open Champion Sloane Stephens Runner - up Madison Keys Final score 6 -- 3, 6 -- 0 Details Draw 128 (16 Q / 8 WC) Seeds 32 Events Singles
men women boys girls Doubles men women mixed boys girls Legends men women mixed WC Singles men women quad WC Doubles men women quad ← 2016 US Open 2018 →
</item 79>

<item 80>
Kevin Durant
35 retired by the University of Texas FIBA World Championship MVP (2010) 2 × USA Basketball Male Athlete of the Year (2010, 2016) McDonald's All - American Game
MVP (2007) Stats at NBA.com Stats at Basketball-Reference.com Medals (hide) Men's basketball Representing United States Olympic Games 2012 London Team 2016 Rio
de Janeiro Team World Championship 2010 Turkey Team
</item 80>

<item 81>
Table tennis at the 2012 Summer Paralympics
Table tennis at the 2012 Summer Paralympics in London took place from Thursday 30 August to Saturday 8 September 2012 at ExCeL Exhibition Centre. 276 athletes,
174 men and 102 women, competed in 29 events. Table tennis events have been held at the Paralympics since the first Games in Rome in 1960.
</item 81>

<item 82>
Isaac Ntiamoah
He was a member of the Australian 4 × 100 m relay team that equalled the Australian record when they qualified for the finals at the 2012 London Olympics. In
the final the team finished sixth. Ntiamoah also took a fourth place in the relay at the 2010 Commonwealth Games.
</item 82>

<item 83>
Zack Wheeler
Zachary Harrison Wheeler (born May 30, 1990) is an American professional baseball pitcher for the New York Mets of Major League Baseball (MLB). He was drafted
by the San Francisco Giants with the sixth overall pick in the 2009 MLB Draft. Wheeler was then traded to the Mets in 2011, and made his major league debut with
the team in 2013. Prior to being drafted he attended East Paulding High School in Dallas, Georgia.
</item 83>

<item 84>
Michael Lambert (snowboarder)
Michael Lambert (born June 25, 1986) is a Canadian snowboarder who currently resides in Toronto, Ontario. Michael competes in the Alpine disciplines, Parallel
GS and Parallel Slalom. Lambert has been on the Canadian National Team since 2002 and is currently working with coaches Mark Fawcett and Sylvain Jean. He is
also the Slap cup champion of Stoney island
</item 84>

<item 85>
2017 Wimbledon Championships – Men's Singles
Men's Singles 2017 Wimbledon Championships Champion Roger Federer Runner - up Marin Čilić Final score 6 -- 3, 6 -- 1, 6 -- 4 Details Draw 128 (16 Q / 8 WC)
Seeds 32 Events Singles men women boys girls Doubles men women mixed boys girls Legends men women seniors WC Doubles men women ← 2016 Wimbledon Championships
2018 →
</item 85>

<item 86>
2007 Guangzhou International Women's Open
The 2007 Guangzhou International Women's Open was a tennis tournament played on outdoor hard courts. It was the 4th edition of the Guangzhou International
Women's Open, and was a Tier III event on the 2007 Sony Ericsson WTA Tour. It was held in Guangzhou, People's Republic of China, from September 24 through
September 30, 2009. Total prize money for the tournament was $175,000.
</item 86>

<item 87>
2015 Australian Open – Men's Singles
Men's Singles 2015 Australian Open Champion Novak Djokovic Runner - up Andy Murray Final score 7 -- 6, 6 -- 7, 6 -- 3, 6 -- 0 Details Draw 128 (16 Q / 8 WC)
Seeds 32 Events Singles men women boys girls Doubles men women mixed boys girls Legends men women mixed WC Singles men women quad WC Doubles men women quad ←
2014 Australian Open 2016 →
</item 87>

<item 88>
Sheridan Snyder Tennis Center
The Sheridan Snyder Tennis Center at the University of Virginia opened in 1997 right next to Memorial Gymnasium. The 13-court facility showcases Virginia's
men's and women's tennis teams.
</item 88>

<item 89>
2010 Sony Ericsson Open – Men's Singles
Andy Roddick beat Tomáš Berdych 7–5, 6–4 to win his first Masters 1000 event since 2006. It was his second title at the Sony Ericsson Open and his second title
of 2010.
</item 89>

<item 90>
1963 Open Championship
1963 Open Championship Tournament information Dates 10 -- 13 July 1963 Location Lytham St Annes, England Course (s) Royal Lytham & St Annes Golf Club Statistics
Par 70 Length 6,836 yards (6,251 m) Field 120 players, 47 after cut Cut 149 (+ 9) Prize fund £8,500 $23,800 Winner's share £1,500 $4,200 Champion Bob Charles
277 (− 3), playoff ← 1962 1964 →
</item 90>

<item 91>
List of Grand Slam women's doubles champions
Titles Players 31 / Martina Navratilova 21 Louise Brough Clapp, Margaret Osborne duPont, Pam Shriver 19 Margaret Court 18 / / Natasha Zvereva 17 Elizabeth Ryan,
/ Gigi Fernández 16 Billie Jean King 14 Doris Hart, Serena Williams, Venus Williams 13 Darlene Hard, Martina Hingis 12 Shirley Fry Irvin, Thelma Coyne Long,
Jana Novotná 11 Sarah Palfrey Cooke, Maria Bueno 10 Nancye Wynne Bolton, Virginia Ruano Pascual 9 Helen Wills Moody, Simonne Mathieu, Rosemary Casals, Helena
Suková 8 Suzanne Lenglen, Judy Tegart Dalton, Paola Suárez 7 Juliette Atkinson, Hazel Hotchkiss Wightman, Lesley Turner Bowrey, Françoise Dürr 6 Mary Browne,
Alice Marble, Evonne Goolagong Cawley, Betty Stöve, Arantxa Sánchez Vicario, Lisa Raymond 5 Daphne Akhurst Cozens, Althea Gibson, Renée Schuurman,
</item 91>

<item 92>
2018 Wimbledon Championships
2018 Wimbledon Championships Date 2 -- 15 July Edition 132nd Grand Slam (ITF) Draw 128S / 64D / 48XD Prize money £34,000,000 Surface Grass Location Church Road
SW19, Wimbledon, London,
</item 92>

<item 93>
UEFA Men's Player of the Year Award
Year Player Club UEFA Best Player in Europe Award 2010 -- 11 Lionel Messi Barcelona 2011 -- 12 Andrés Iniesta Barcelona 2012 -- 13 Franck Ribéry Bayern Munich
2013 -- 14 Cristiano Ronaldo Real Madrid 2014 -- 15 Lionel Messi Barcelona 2015 -- 16 Cristiano Ronaldo Real Madrid UEFA Men's Player of the Year Award 2016 --
17 Cristiano Ronaldo Real Madrid
</item 93>

<item 94>
Édouard Roger-Vasselin
Édouard Roger-Vasselin (; born 28 November 1983) is a male tennis player from France. He won the men's doubles title at Roland Garros in 2014, partnering Julien
Benneteau. He is the son of 1983 French Open semifinalist Christophe Roger-Vasselin.
</item 94>

<item 95>
LeBron James
Basketball (2001 -- 2003) Stats at NBA.com Stats at Basketball-Reference.com Medals (hide) Men's basketball Representing the United States Olympic Games 2008
Beijing Team 2012 London Team 2004 Athens Team FIBA World Championship 2006 Japan FIBA Americas Championship 2007 Las Vegas
</item 95>

<item 96>
List of Grand Slam women's doubles champions
Althea Gibson, Renée Schuurman, Helen Gourlay Cawley, Anne Smith, Kathy Jordan, Cara Black, / Liezel Huber, Sara Errani, Roberta Vinci, Bethanie Mattek - Sands,
Lucie Šafářová
</item 96>

<item 97>
1980 Wimbledon Championships – Men's singles final
The 1980 Wimbledon Men's Singles final was the championship tennis match of the Men's Singles tournament at the 1980 Wimbledon Championships. In the final,
Björn Borg defeated John McEnroe 1 -- 6, 7 -- 5, 6 -- 3, 6 -- 7, 8 -- 6 to win the match. It was regarded at the time as the greatest match ever played. It
would be another 28 years before the 2008 Wimbledon men's singles final between Roger Federer and Rafael Nadal would rival the match as the greatest ever
played.
</item 97>

<item 98>
You Wenhui
You Wenhui (; born October 20, 1979 in Shanghai) is a female Chinese beach volleyball player who competed in the 2004 Summer Olympics.
</item 98>

<item 99>
Marko Jevtović
Marko Jevtović (, born 5 January 1987 in Belgrade, SR Serbia, Yugoslavia) is a Serbian table tennis player. At the 2009 Summer Universiade, he won a bronze
medal in the Men's doubles. He competed at the 2012 Summer Olympics in the Men's singles, but was defeated in the first round.
</item 99>
=== END ITEM id=6ebb2cb61b337533 ===

=== ITEM id=d7f7d86bf9783dee ===
Gold sentences and facts:
Sentence 0: Fair Oaks is bounded on the south side by the American River, and Rancho Cordova, on the north side by the city of Citrus Heights, on the west side by Carmichael, and the east side by Orangevale and Folsom. Fair Oaks has a mix of suburban and semi-rural neighborhoods.
  Fact 0.0: Fair Oaks is bounded on the south side by the American River and Rancho Cordova.
  Fact 0.1: Fair Oaks is bounded on the north side by the city of Citrus Heights.
  Fact 0.2: Fair Oaks is bounded on the west side by Carmichael.
  Fact 0.3: Fair Oaks is bounded on the east side by Orangevale and Folsom.
  Fact 0.4: Fair Oaks has a mix of suburban and semi-rural neighborhoods.
Sentence 1: Bella Vista High School is a public high school in Fair Oaks, California and a member of the San Juan Unified School District. In 2003, the California Department of Education's School Recognition Program honored Bella Vista High School as a "California Distinguished School". It was also the only school in Sacramento County to receive this honor in 2003. In 2009, it received the same recognition again from the California Department of Education. On November 18, 2010, the school celebrated its 50th anniversary with a special presentation for all past and current students. The presentation included a guided tour of the school spotlighting where changes have been made throughout the campus since the school's foundation in 1960.
  Fact 1.0: Bella Vista High School is a public high school in Fair Oaks, California.
  Fact 1.1: Bella Vista High School is a member of the San Juan Unified School District.
  Fact 1.2: In 2003, the California Department of Education's School Recognition Program honored Bella Vista High School as a 'California Distinguished School'.
  Fact 1.3: Bella Vista High School was the only school in Sacramento County to receive this honor in 2003.
  Fact 1.4: In 2009, Bella Vista High School received the same recognition again from the California Department of Education.
  Fact 1.5: On November 18, 2010, Bella Vista High School celebrated its 50th anniversary with a special presentation for all past and current students.
  Fact 1.6: The 50th anniversary presentation included a guided tour of the school spotlighting where changes have been made throughout the campus.
  Fact 1.7: Bella Vista High School was founded in 1960.

Retrieved items:
<item 1>
Buena Vista High School (Texas)
Buena Vista High School or Buena Vista School is a public high school located in Imperial, Texas (USA) and classified as a 1A school by the UIL. It is part of
the Buena Vista Independent School District located in extreme north central Pecos County. In 2015, the school was rated "Met Standard" by the Texas Education
Agency.
</item 1>

<item 2>
Bayview, Humboldt County, California
Bayview (also, Bay View) is a census-designated place (CDP) located adjacent to the City of Eureka in Humboldt County, California, United States. The population
was 2,510 at the 2010 census, up from 2,359 at the 2000 census. Many locals consider this area as part of "Pine Hill."
</item 2>

<item 3>
San Francisco Bay Area
The ``East Bay ''is the densest region of the Bay Area outside of San Francisco and includes cities and towns in Alameda and Contra Costa counties, centered
around Oakland. As one of the larger subregions, the East Bay includes a variety of enclaves, including the suburban Tri-Valley area and the highly urban
western part of the subregion that runs alongside the bay. The`` Peninsula'' subregion includes the cities and towns on the San Francisco Peninsula, excluding
the titular city of San Francisco. Its eastern half, which runs alongside the Bay, is highly populated while its less populated western coast traces the
coastline of the Pacific Ocean and is known for its open space and hiking trails. Roughly coinciding with the borders of San Mateo county, it also includes the
northwestern Santa Clara county cities of Palo Alto, Mountain View, and Los Altos. The ``South Bay ''includes all of the rest of the cities in Santa Clara
county, centered around San Jose, the largest city in Northern California. It is roughly synonymous with Silicon Valley due to its high concentration of tech
companies, although the industry also has a significant presence in the rest of the Bay Area.
</item 3>

<item 4>
Bella Vista High School
Bella Vista High School is a public high school in Fair Oaks, California and a member of the San Juan Unified School District. In 2003, the California
Department of Education's School Recognition Program honored Bella Vista High School as a "California Distinguished School". It was also the only school in
Sacramento County to receive this honor in 2003. In 2009, it received the same recognition again from the California Department of Education. On November 18,
2010, the school celebrated its 50th anniversary with a special presentation for all past and current students. The presentation included a guided tour of the
school spotlighting where changes have been made throughout the campus since the school's foundation in 1960.
</item 4>

<item 5>
San Francisco
San Francisco is located on the West Coast of the United States at the north end of the San Francisco Peninsula and includes significant stretches of the
Pacific Ocean and San Francisco Bay within its boundaries. Several picturesque islands—Alcatraz, Treasure Island and the adjacent Yerba Buena Island, and small
portions of Alameda Island, Red Rock Island, and Angel Island—are part of the city. Also included are the uninhabited Farallon Islands, offshore in the Pacific
Ocean. The mainland within the city limits roughly forms a "seven-by-seven-mile square", a common local colloquialism referring to the city's shape, though its
total area, including water, is nearly .
</item 5>

<item 6>
San Francisco Bay Area
The`` North Bay'' includes Marin, Sonoma, Napa, and Solano counties, and is the largest and least populated subregion. The western counties of Marin and Sonoma
are encased by the Pacific Ocean on the west and the bay on the east, and are characterized by its mountainous and woody terrain. Sonoma and Napa counties are
known internationally for their grape vineyards and wineries, and Solano county to the east, centered around Vallejo, is the fastest growing region in the Bay
Area.
</item 6>

<item 7>
History of Sacramento, California
The history of Sacramento, California, began with its founding by Samuel Brannan and John Augustus Sutter, Jr. in 1848 around an embarcadero that his father,
John Sutter, Sr. constructed at the confluence of the American and Sacramento Rivers a few years prior.
</item 7>

<item 8>
Rio Linda High School
Rio Linda High School is a high school located in Rio Linda, Sacramento, CA. It has an enrollment of 2,035 students. It is part of the Twin Rivers Unified
School District, and was formerly part of the Grant Unified School District.
</item 8>

<item 9>
Sierra Linda High School
Sierra Linda High School is a high school located in the west part of Phoenix, Arizona, USA, administered by the Tolleson Union High School District. It had
1,787 students as of October 1, 2013. It opened in 2008; due to facility issues, students attended the first semester of classes at La Joya Community High
School, then moved into the campus in January 2009. Students of the 2012 cohort were the first graduating class, with approximately 355 students.
</item 9>

<item 10>
Fair Oaks, California
Fair Oaks is bounded on the south side by the American River, and Rancho Cordova, on the north side by the city of Citrus Heights, on the west side by
Carmichael, and the east side by Orangevale and Folsom. Fair Oaks has a mix of suburban and semi-rural neighborhoods.
</item 10>
=== END ITEM id=d7f7d86bf9783dee ===

=== ITEM id=3473f15b66678f10 ===
Gold sentences and facts:
Sentence 0: Israel (/ˈɪzreɪəl/ or /ˈɪzriːəl/; Hebrew: יִשְׂרָאֵל‎ Yisrā'el; Arabic: إِسْرَائِيل‎ Isrāʼīl), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל‎ Medīnat Yisrā'el [mediˈnat jisʁaˈʔel] ( listen); Arabic: دولة إِسْرَائِيل‎ Dawlat Isrāʼīl [dawlat ʔisraːˈʔiːl]), is a sovereign state in Western Asia. The country is situated in the Middle East at the southeastern shore of the Mediterranean Sea and the northern shore of the Gulf of Aqaba in the Red Sea. It shares land borders with Lebanon to the north, Syria in the northeast, Jordan on the east, the Palestinian territories (which are claimed by the State of Palestine and are partially controlled by Israel) comprising the West Bank and Gaza Strip to the east and west, respectively, and Egypt to the southwest. It contains geographically diverse features within its relatively small area. Israel's financial and technology center is Tel Aviv while Jerusalem is both the self-designated capital and most populous individual city under the country's governmental administration. Israeli sovereignty over Jerusalem is internationally unrecognized.[note 1]
  Fact 0.0: Israel is a sovereign state in Western Asia.
  Fact 0.1: Israel's Hebrew name is Yisrā'el and its Arabic name is Isrāʼīl.
  Fact 0.2: Israel is officially the State of Israel.
  Fact 0.3: The State of Israel's Hebrew name is Medīnat Yisrā'el.
  Fact 0.4: The State of Israel's Arabic name is Dawlat Isrāʼīl.
  Fact 0.5: Israel is situated in the Middle East at the southeastern shore of the Mediterranean Sea.
  Fact 0.6: Israel is situated at the northern shore of the Gulf of Aqaba in the Red Sea.
  Fact 0.7: Israel shares land borders with Lebanon to the north.
  Fact 0.8: Israel shares a land border with Syria in the northeast.
  Fact 0.9: Israel shares a land border with Jordan on the east.
  Fact 0.10: The Palestinian territories comprise the West Bank and Gaza Strip, to the east and west of Israel respectively.
  Fact 0.11: The Palestinian territories are claimed by the State of Palestine.
  Fact 0.12: The Palestinian territories are partially controlled by Israel.
  Fact 0.13: Israel shares a land border with Egypt to the southwest.
  Fact 0.14: Israel contains geographically diverse features within its relatively small area.
  Fact 0.15: Israel's financial and technology center is Tel Aviv.
  Fact 0.16: Jerusalem is Israel's self-designated capital.
  Fact 0.17: Jerusalem is the most populous individual city under Israel's governmental administration.
  Fact 0.18: Israeli sovereignty over Jerusalem is internationally unrecognized.
Sentence 1: The area of modern - day Saudi Arabia formerly consisted of four distinct regions: Hejaz, Najd and parts of Eastern Arabia (Al - Ahsa) and Southern Arabia ('Asir). The Kingdom of Saudi Arabia was founded in 1932 by Ibn Saud. He united the four regions into a single state through a series of conquests beginning in 1902 with the capture of Riyadh, the ancestral home of his family, the House of Saud. Saudi Arabia has since been an absolute monarchy, effectively a hereditary dictatorship governed along Islamic lines. The ultraconservative Wahhabi religious movement within Sunni Islam has been called ``the predominant feature of Saudi culture '', with its global spread largely financed by the oil and gas trade. Saudi Arabia is sometimes called`` the Land of the Two Holy Mosques'' in reference to Al - Masjid al - Haram (in Mecca) and Al - Masjid an - Nabawi (in Medina), the two holiest places in Islam. As of 2013, the state had a total population of 28.7 million, of which 20 million were Saudi nationals and 8 million were foreigners. As of 2017, the population is 33 million. The state's official language is Arabic.
  Fact 1.0: The area of modern-day Saudi Arabia formerly consisted of four distinct regions.
  Fact 1.1: The four former regions of modern-day Saudi Arabia were Hejaz, Najd, parts of Eastern Arabia (Al-Ahsa), and Southern Arabia ('Asir).
  Fact 1.2: The Kingdom of Saudi Arabia was founded in 1932 by Ibn Saud.
  Fact 1.3: Ibn Saud united the four regions into a single state.
  Fact 1.4: Ibn Saud united the four regions through a series of conquests beginning in 1902.
  Fact 1.5: Ibn Saud's conquests began in 1902 with the capture of Riyadh.
  Fact 1.6: Riyadh was the ancestral home of Ibn Saud's family, the House of Saud.
  Fact 1.7: Saudi Arabia has since been an absolute monarchy.
  Fact 1.8: Saudi Arabia is effectively a hereditary dictatorship governed along Islamic lines.
  Fact 1.9: The ultraconservative Wahhabi religious movement within Sunni Islam has been called 'the predominant feature of Saudi culture'.
  Fact 1.10: The global spread of Wahhabism is largely financed by the oil and gas trade.
  Fact 1.11: Saudi Arabia is sometimes called 'the Land of the Two Holy Mosques'.
  Fact 1.12: 'The Land of the Two Holy Mosques' refers to Al-Masjid al-Haram in Mecca and Al-Masjid an-Nabawi in Medina.
  Fact 1.13: Mecca and Medina are the two holiest places in Islam.
  Fact 1.14: As of 2013, Saudi Arabia had a total population of 28.7 million.
  Fact 1.15: As of 2013, 20 million of Saudi Arabia's population were Saudi nationals.
  Fact 1.16: As of 2013, 8 million of Saudi Arabia's population were foreigners.
  Fact 1.17: As of 2017, Saudi Arabia's population is 33 million.
  Fact 1.18: The state's official language is Arabic.
Sentence 2: The Kingdom of Saudi Arabia is a country situated in Southwest Asia, the largest country of Arabia, bordering the Persian Gulf and the Red Sea, north of Yemen. Its extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping (especially crude oil) through the Persian Gulf and Suez Canal. The kingdom occupies 80% of the Arabian Peninsula. Most of the country's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen (formerly two separate countries: the Yemen Arab Republic or North Yemen; and the People's Democratic Republic of Yemen or South Yemen) are undefined, so the exact size of the country remains unknown. The Saudi government estimate is at 2,217,949 square kilometres, while other reputable estimates vary between 2,149,690 and 2,240,000 sq. kilometres. Less than 1% of the total area is suitable for cultivation, and in the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
  Fact 2.0: The Kingdom of Saudi Arabia is a country in Southwest Asia.
  Fact 2.1: The Kingdom of Saudi Arabia is the largest country of Arabia.
  Fact 2.2: The Kingdom of Saudi Arabia borders the Persian Gulf and the Red Sea.
  Fact 2.3: The Kingdom of Saudi Arabia lies north of Yemen.
  Fact 2.4: Saudi Arabia's extensive coastlines provide great leverage on shipping, especially crude oil, through the Persian Gulf and Suez Canal.
  Fact 2.5: The kingdom occupies 80% of the Arabian Peninsula.
  Fact 2.6: Most of Saudi Arabia's boundaries with the United Arab Emirates, Oman, and the Republic of Yemen are undefined.
  Fact 2.7: The exact size of Saudi Arabia remains unknown.
  Fact 2.8: Yemen was formerly two separate countries: the Yemen Arab Republic (North Yemen) and the People's Democratic Republic of Yemen (South Yemen).
  Fact 2.9: The Saudi government estimate of the country's area is 2,217,949 square kilometres.
  Fact 2.10: Other reputable estimates of Saudi Arabia's area vary between 2,149,690 and 2,240,000 sq. kilometres.
  Fact 2.11: Less than 1% of Saudi Arabia's total area is suitable for cultivation.
  Fact 2.12: In the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
Sentence 3: Strangers No More is a 2010 short documentary film about a school in Tel Aviv, Israel, where children from 48 different countries and diverse backgrounds come together to learn. The parents of these children are among over 300,000 transnational migrant workers who have arrived in Israel—some with government authorization and others undocumented.
  Fact 3.0: Strangers No More is a 2010 short documentary film.
  Fact 3.1: Strangers No More is about a school in Tel Aviv, Israel.
  Fact 3.2: At the school, children from 48 different countries and diverse backgrounds come together to learn.
  Fact 3.3: The parents of these children are among over 300,000 transnational migrant workers who have arrived in Israel.
  Fact 3.4: Some of these transnational migrant workers arrived in Israel with government authorization.
  Fact 3.5: Some of these transnational migrant workers in Israel are undocumented.

Retrieved items:
<item 1>
Iran
Iran (/aɪˈræn/ or i/ɪˈrɑːn/; Persian: Irān – ایران‎‎ [ʔiːˈɾɒːn] ( listen)), also known as Persia (/ˈpɜːrʒə/ or /ˈpɜːrʃə/), officially the Islamic Republic of
Iran (جمهوری اسلامی ایران – Jomhuri ye Eslāmi ye Irān [d͡ʒomhuːˌɾije eslɒːˌmije ʔiːˈɾɒːn]), is a sovereign state in Western Asia. It is bordered to the
northwest by Armenia, the de facto Nagorno-Karabakh Republic, and Azerbaijan; to the north by Kazakhstan and Russia across the Caspian Sea; to the northeast by
Turkmenistan; to the east by Afghanistan and Pakistan; to the south by the Persian Gulf and the Gulf of Oman; and to the west by Turkey and Iraq.
</item 1>

<item 2>
Arabian Sea
The Arabian Sea is a region of the northern Indian Ocean bounded on the northeast and east by the Indian Peninsula on the west by Somalia and the Arabian
Peninsula, on the north by Pakistan and Iran and on the South by the Maldives. Historically the sea has been known by other names including the Erythraean Sea
and the Persian Sea. Its total area is 3,862,000 km (1,491,000 sq mi) and its maximum depth is 4,652 metres (15,262 ft). The Gulf of Aden is in the southwest,
connecting the Arabian Sea to the Red Sea through the strait of Bab - el - Mandeb, and the Gulf of Oman is in the northwest, connecting it to the Persian Gulf.
</item 2>

<item 3>
Gulf War
The Gulf War (2 August 1990 -- 28 February 1991), codenamed Operation Desert Shield (2 August 1990 -- 17 January 1991) for operations leading to the buildup of
troops and defence of Saudi Arabia and Operation Desert Storm (17 January 1991 -- 28 February 1991) in its combat phase, was a war waged by coalition forces
from 35 nations led by the United States against Iraq in response to Iraq's invasion and annexation of Kuwait.
</item 3>

<item 4>
Near East
The Encyclopædia Britannica defines the Near East as including Armenia, Azerbaijan, Bahrain, Cyprus, Egypt, Georgia, Iran, Iraq, Israel, Jordan, Kuwait,
Lebanon, Libya, Oman, Palestine, Qatar, Saudi Arabia, Sudan, Syria, Turkey, the United Arab Emirates, the West Bank, and Yemen. The Food and Agriculture
Organization (FAO) of the United Nations defines the region similarly, but also includes Afghanistan while excluding the countries of North Africa and the
Palestinian territories. According to the National Geographic Society, the terms Near East and Middle East denote the same territories and are 'generally
accepted as comprising the countries of the Arabian Peninsula, Cyprus, Egypt, Iraq, Iran, Israel, Jordan, Lebanon, Palestinian territories, Syria, and Turkey'.
</item 4>

<item 5>
Near East
Subsequently with the disgrace of "Near East" in diplomatic and military circles, "Middle East" prevailed. However, "Near East" continues in some circles at the
discretion of the defining agency or academic department. They are not generally considered distinct regions as they were at their original definition.
</item 5>

<item 6>
Bering Sea
The Bering Sea is separated from the Gulf of Alaska by the Alaska Peninsula. It covers over and is bordered on the east and northeast by Alaska, on the west by
Russian Far East and the Kamchatka Peninsula, on the south by the Alaska Peninsula and the Aleutian Islands and on the far north by the Bering Strait, which
connects the Bering Sea to the Arctic Ocean's Chukchi Sea. Bristol Bay is the portion of the Bering Sea which separates the Alaska Peninsula from mainland
Alaska. The Bering Sea is named for Vitus Bering, a Danish navigator in Russian service, who in 1728 was the first European to systematically explore it,
sailing from the Pacific Ocean northward to the Arctic Ocean.
</item 6>

<item 7>
Near East
The regions in their inventory were Assyria, Chaldea, Mesopotamia, Persia, Armenia, Egypt, Arabia, Syria, Palestine, Ethiopia, Caucasus, Libya, Anatolia and
Abyssinia. Explicitly excluded is India. No mention is made of the Balkans.
</item 7>

<item 8>
Kharg Island
Kharg Island () is a continental island in the Persian Gulf belonging to Iran. The island is located off the coast of Iran and northwest of the Strait of
Hormuz. Administered by the adjacent coastal Bushehr Province, Kharg Island provides a sea port for the export of oil and extends Iranian territorial sea claims
into the Persian Gulf oil fields. Located on Kharg Island is Kharg, the only city in the Kharg District.
</item 8>

<item 9>
Strangers No More
Strangers No More is a 2010 short documentary film about a school in Tel Aviv, Israel, where children from 48 different countries and diverse backgrounds come
together to learn. The parents of these children are among over 300,000 transnational migrant workers who have arrived in Israel—some with government
authorization and others undocumented.
</item 9>

<item 10>
Arabian Peninsula
Before the modern era, it was divided into four distinct regions: Hejaz (Tihamah), Najd (Al - Yamama), Southern Arabia (Hadhramaut) and Eastern Arabia. Hejaz
and Najd make up most of Saudi Arabia. Southern Arabia consists of Yemen and some parts of Saudi Arabia (Najran, Jizan, Asir) and Oman (Dhofar). Eastern Arabia
consists of the entire coastal strip of the Persian Gulf.
</item 10>
=== END ITEM id=3473f15b66678f10 ===
