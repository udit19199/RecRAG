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

=== ITEM id=61995b22dd2d9797 ===
Gold sentences and facts:
Sentence 0: Andy Murray and Jamie Murray were the defending champions but decided to participate at Basel instead. The brothers Bob and Mike Bryan became the new champions, defeating Eric Butorac and Jean-Julien Rojer in the final.
  Fact 0.0: Andy Murray and Jamie Murray were the defending champions.
  Fact 0.1: Andy Murray and Jamie Murray decided to participate at Basel instead of defending their title there.
  Fact 0.2: Bob Bryan and Mike Bryan became the new champions.
  Fact 0.3: Bob Bryan and Mike Bryan defeated Eric Butorac and Jean-Julien Rojer in the final.
Sentence 1: Novak Djokovic was the two - time defending champion in the Gentlemen's Singles, but he lost in the third round to Sam Querrey, ending a 30 - match winning streak in Grand Slams and Djokovic's hopes of becoming the first man to achieve the golden calendar slam. The Gentlemen's Singles title was won by Andy Murray. Serena Williams successfully defended her Ladies' Singles title and equaled Steffi Graf's Open Era record of 22 major singles titles.
  Fact 1.0: Novak Djokovic was the two-time defending champion in the Gentlemen's Singles.
  Fact 1.1: Novak Djokovic lost in the third round to Sam Querrey.
  Fact 1.2: Djokovic's loss to Sam Querrey ended a 30-match winning streak in Grand Slams.
  Fact 1.3: Djokovic's loss to Sam Querrey ended his hopes of becoming the first man to achieve the golden calendar slam.
  Fact 1.4: The Gentlemen's Singles title was won by Andy Murray.
  Fact 1.5: Serena Williams successfully defended her Ladies' Singles title.
  Fact 1.6: Serena Williams equaled Steffi Graf's Open Era record of 22 major singles titles.

Retrieved items:
<item 1>
2012 US Open – Men's singles final
The 2012 US Open Men's Singles final was the championship tennis match of the Men's Singles tournament at the 2012 US Open. In the final, Andy Murray defeated
defending champion Novak Djokovic 7 -- 6, 7 -- 5, 2 -- 6, 3 -- 6, 6 -- 2 to win the match. It was the equal - longest US Open men's final in history, lasting 4
hours and 54 minutes (equalling the 1988 US Open final played by Ivan Lendl and Mats Wilander), and the equal second - longest men's final in the Open era, only
behind the 2012 Australian Open final. By winning the 2012 US Open, Murray became the first British man since Fred Perry in 1936 to win a Grand Slam singles
title, and the first British man in the Open Era to do so. The match is a significant part of the rivalry between the two players. This match also marked a
milestone for Murray, as it was his 100th match win at a grand slam tournament.
</item 1>

<item 2>
2017 Wimbledon Championships – Men's Singles
Men's Singles 2017 Wimbledon Championships Champion Roger Federer Runner - up Marin Čilić Final score 6 -- 3, 6 -- 1, 6 -- 4 Details Draw 128 (16 Q / 8 WC)
Seeds 32 Events Singles men women boys girls Doubles men women mixed boys girls Legends men women seniors WC Doubles men women ← 2016 Wimbledon Championships
2018 →
</item 2>

<item 3>
Alex Partridge
Alex Partridge (born 25 January 1981 in San Francisco) is a British rower, and an Olympic silver and bronze medallist.
</item 3>

<item 4>
Marko Jevtović
Marko Jevtović (, born 5 January 1987 in Belgrade, SR Serbia, Yugoslavia) is a Serbian table tennis player. At the 2009 Summer Universiade, he won a bronze
medal in the Men's doubles. He competed at the 2012 Summer Olympics in the Men's singles, but was defeated in the first round.
</item 4>

<item 5>
Kate Kellaway
The daughter of the Australians Bill and Deborah Kellaway, she is the older sister of the journalist Lucy Kellaway. Both siblings were educated at the Camden
School for Girls, where their mother was a teacher, and at Lady Margaret Hall, Oxford, where Kate Kellaway read English.
</item 5>

<item 6>
2016 Wimbledon Championships
Novak Djokovic was the two - time defending champion in the Gentlemen's Singles, but he lost in the third round to Sam Querrey, ending a 30 - match winning
streak in Grand Slams and Djokovic's hopes of becoming the first man to achieve the golden calendar slam. The Gentlemen's Singles title was won by Andy Murray.
Serena Williams successfully defended her Ladies' Singles title and equaled Steffi Graf's Open Era record of 22 major singles titles.
</item 6>

<item 7>
US Open (tennis)
The US Open is held annually, starting on the last Monday in August, and lasting for two weeks into September, with the middle weekend coinciding with the Labor
Day holiday. The main tournament consists of five event championships: men's and women's singles, men's and women's doubles, and mixed doubles, with additional
tournaments for senior, junior, and wheelchair players. Since 1978, the tournament has been played on acrylic hard courts at the USTA Billie Jean King National
Tennis Center in Flushing Meadows -- Corona Park, Queens, New York City. The US Open is owned and organized by the United States Tennis Association (USTA), a
not - for - profit organization. Net proceeds from ticket sales, sponsorships, and television deals are used to promote the development of tennis in the United
States.
</item 7>

<item 8>
Lewis Hamilton
11 8 17 381 1st 2016 Formula One 21 10 12 17 380 2nd 2017 Formula One 16 8 10 7 11 306 * 1st *
</item 8>

<item 9>
Bryton James
Bryton Eric McClure (born August 17, 1986), also credited as Bryton James and Bryton, is an American actor, voice artist and singer. As a child actor, he played
Richie Crawford on the ABC / CBS sitcom, Family Matters. He currently plays Devon Hamilton on the CBS soap opera The Young and the Restless.
</item 9>

<item 10>
1992 BMW Open
The 1992 BMW Open was an Association of Tennis Professionals men's tennis tournament held in Munich, Germany. It was the 76th edition of the edition of the
tournament and was held from 27 April through 4 May 1992. Magnus Larsson won the singles title.
</item 10>

<item 11>
Lewis Hamilton
Masters of Formula 3 0 0 0 0 N / A 14th 2005 Formula 3 Euro Series ASM Formule 3 20 15 13 10 17 172 1st Masters of Formula 3 N / A 1st 2006 GP2 Series ART Grand
Prix 21 5 7 14 114 1st 2007 Formula One Vodafone McLaren Mercedes 17 6 12 109 2nd 2008 Formula One 18 5 7 10 98 1st 2009 Formula One 17 0 5 49 5th Formula One
19 5 9 240 4th 2011 Formula One 19 6 227 5th 2012 Formula One 20 7 7 190 4th 2013 Formula One Mercedes AMG Petronas F1 Team 19 5 5 189 4th 2014 Formula One 19
11 7 7 16 384 1st 2015 Formula One 19 10 11 8 17 381 1st 2016 Formula One 21 10
</item 11>

<item 12>
2016 UEFA Champions League Final
The 2016 UEFA Champions League Final was the final match of the 2015 -- 16 UEFA Champions League, the 61st season of Europe's premier club football tournament
organised by UEFA, and the 24th season since it was renamed from the European Champion Clubs' Cup to the UEFA Champions League. It was played at the San Siro
stadium in Milan, Italy, on 28 May 2016, between Spanish teams Real Madrid and Atlético Madrid, in a repeat of the 2014 final. It was the second time in the
tournament's history that both finalists were from the same city. Real Madrid won 5 -- 3 on a penalty shoot - out after a 1 -- 1 draw at the end of extra time,
securing a record - extending 11th title in the competition.
</item 12>

<item 13>
French Open
The French Open (French: Championnats Internationaux de France de Tennis), also called Roland - Garros (French: (ʁɔlɑ̃ ɡaʁos)), is a major tennis tournament
held over two weeks between late May and early June at the Stade Roland - Garros in Paris, France. The venue is named after the French aviator Roland Garros. It
is the premier clay court tennis championship event in the world and the second of four annual Grand Slam tournaments, the other three being the Australian
Open, Wimbledon and the US Open. The French Open is currently the only Grand Slam event held on clay, and it is the zenith of the spring clay court season.
Because of the seven rounds needed for a championship, the slow - playing surface and the best - of - five - set men's singles matches (without a tiebreak in
the final set), the event is widely considered to be the most physically demanding tennis tournament in the world.
</item 13>

<item 14>
1963 Open Championship
1963 Open Championship Tournament information Dates 10 -- 13 July 1963 Location Lytham St Annes, England Course (s) Royal Lytham & St Annes Golf Club Statistics
Par 70 Length 6,836 yards (6,251 m) Field 120 players, 47 after cut Cut 149 (+ 9) Prize fund £8,500 $23,800 Winner's share £1,500 $4,200 Champion Bob Charles
277 (− 3), playoff ← 1962 1964 →
</item 14>

<item 15>
2011 Family Circle Cup – Doubles
Mirza and Vesnina reached the final, where they won against the American pair of Bethanie Mattek-Sands and Meghann Shaughnessy 6–4, 6–4.
</item 15>

<item 16>
2011 Wimbledon Championships
The 2011 Wimbledon Championships was a tennis tournament played on grass courts at the All England Lawn Tennis and Croquet Club in Wimbledon, London in England.
It was the 125th edition of the Wimbledon Championships and were held from 20 June to 3 July 2011. It was the third Grand Slam tennis event of the year and was
part of the ATP World Tour, the WTA Tour, the ITF Junior Tour and the NEC Tour. The championships were organised by the All England Lawn Tennis and Croquet Club
and the International Tennis Federation.
</item 16>

<item 17>
My Dad Is Better than Your Dad
My Dad Is Better than Your Dad was a reality sports TV show on NBC that premiered on February 18, 2008. The show was produced by Mark Burnett, producer of other
shows like "Survivor", "The Apprentice", and "Are You Smarter Than a 5th Grader?", and was hosted by actor Dan Cortese. Four teams of children and their fathers
competed in each episode, with the winning team having the chance to win up to $50,000.
</item 17>

<item 18>
Harold Owen
(William) Harold Owen (5 September 1897 - 26 November 1971) was the younger brother and biographer of the English poet and soldier, Wilfred Owen. He was born at
the home of his paternal grandparents in Canon Street, Shrewsbury, Shropshire, where his parents and older siblings then lodged before his father moved on
promotion to a station master's post at Birkenhead in 1898.
</item 18>

<item 19>
Fed Cup
Fed Cup is the premier international team competition in women's tennis, launched in 1963 to celebrate the 50th anniversary of the International Tennis
Federation (ITF). The competition was known as the Federation Cup until 1995. The Fed Cup is the world's largest annual women's international team sports
competition in terms of the number of nations that compete. The current Fed Cup Chairperson is Katrina Adams.
</item 19>

<item 20>
1971 Swedish Open
The 1971 Swedish Open was a combined men's and women's tennis tournament played on outdoor clay courts held in Båstad, Sweden. The event was classified as a
Group C category tournament and was part of the 1971 Grand Prix circuit. It was the 24th edition of the tournament and was held from 5 July through 11 July
1971. Ilie Năstase and Helga Masthoff won the singles titles.
</item 20>

<item 21>
US Open (tennis)
In 1978 the tournament moved from the West Side Tennis Club, Forest Hills, Queens to the larger USTA National Tennis Center in Flushing Meadows, Queens, three
miles to the north. In the process, the tournament switched the court surface from clay, used in the last three years at Forest Hills, to hard courts. Jimmy
Connors is the only individual to have won US Open singles titles on all three surfaces (grass, clay, hardcourt), while Chris Evert is the only woman to win on
two surfaces (clay, hardcourt). The US Open is the only Grand Slam tournament that has been played every year since its inception. During the 2006 US Open, the
complex was renamed the USTA Billie Jean King National Tennis Center in honor of four - time tournament champion and women's tennis pioneer Billie Jean King.
</item 21>

<item 22>
2017 US Open – Women's Singles
Women's Singles 2017 US Open Champion Sloane Stephens Runner - up Madison Keys Final score 6 -- 3, 6 -- 0 Details Draw 128 (16 Q / 8 WC) Seeds 32 Events Singles
men women boys girls Doubles men women mixed boys girls Legends men women mixed WC Singles men women quad WC Doubles men women quad ← 2016 US Open 2018 →
</item 22>

<item 23>
2018 Australian Open – Men's Singles
Men's Singles 2018 Australian Open Champion Roger Federer Runner - up Marin Čilić Final score 6 -- 2, 6 -- 7, 6 -- 3, 3 -- 6, 6 -- 1 Details Draw 128 (16 Q / 8
WC) Seeds 32 Events Singles men women boys girls Doubles men women mixed boys girls Legends men women mixed WC Singles men women quad WC Doubles men women quad
← 2017 Australian Open 2019 →
</item 23>

<item 24>
1980 Wimbledon Championships – Men's singles final
The 1980 Wimbledon Men's Singles final was the championship tennis match of the Men's Singles tournament at the 1980 Wimbledon Championships. In the final,
Björn Borg defeated John McEnroe 1 -- 6, 7 -- 5, 6 -- 3, 6 -- 7, 8 -- 6 to win the match. It was regarded at the time as the greatest match ever played. It
would be another 28 years before the 2008 Wimbledon men's singles final between Roger Federer and Rafael Nadal would rival the match as the greatest ever
played.
</item 24>

<item 25>
The Great British Bake Off (series 8)
This series was won by Sophie Faldo, with Kate Lyon and Steven Carter - Bailey finishing as runners - up.
</item 25>

<item 26>
Shawn Swords
Jeffrey Shawn Swords (born December 27, 1973 in Ottawa, Ontario) is a Canadian basketball player. He played for Canada at the 2000 Summer Olympics.
</item 26>

<item 27>
Julia the Younger
Her younger sister Agrippina the Elder and youngest full brother, Marcus Vipsanius Agrippa Postumus, were named after their natural father only until Agrippa
Postumus was adopted by Augustus as "Marcus Julius Caesar Agrippa Postumus". Likewise, her eldest half-sisters, Vipsania Agrippina and Vipsania Marcella, were
named after their father. Her younger half-brother, unnamed in contemporary sources, was later sometimes dubbed "Tiberillus," after his father Tiberius, and
died young.
</item 27>

<item 28>
1993 US Open – Men's Doubles
The Men's Doubles tournament at the 1993 US Open was held from August 30 to September 12, 1993, on the outdoor hard courts at the USTA National Tennis Center in
New York City, United States. Ken Flach and Rick Leach won the title, defeating Karel Nováček and Martin Damm in the final.
</item 28>

<item 29>
2017 French Open – Men's Singles
Men's Singles 2017 French Open Champion Rafael Nadal Runner - up Stan Wawrinka Final score 6 -- 2, 6 -- 3, 6 -- 1 Details Draw 128 (16 Q / 8 WC) Seeds 32 Events
Singles men women boys girls Doubles men women mixed boys girls Legends − 45 45 + women WC Singles men women WC Doubles men women ← 2016 French Open 2018 →
</item 29>

<item 30>
Giorgi Chantouria
Giorgi Chantouria (, ; born January 23, 1989) is a former tennis player from Georgia, who played on the ITF Futures tournaments and Davis Cup.
</item 30>

<item 31>
Twin of Brothers
Twin of Brothers is a 2004 Hong Kong television series based on the novel of the same Chinese title by Wong Yee. It was broadcast on TVB.
</item 31>

<item 32>
Graham Oberlin-Brown
Graham Oberlin-Brown (born 8 February 1988) is a New Zealand rower. In 2006 (aged 18) along with Peter Taylor he became the Under 23 World Champion in the men's
lightweight double sculls, and in doing so set a new world under 23 best time. In 2008 Oberlin-Brown won his second Under 23 World Championship in the men's
lightweight single (aged 20). At the 2010 World Rowing Championships, he won a silver medal in the lightweight men's pair partnering with James Lassche.
Oberlin-Brown represented New Zealand in rowing from 2006 to 2012.
</item 32>

<item 33>
2017 Australian Open – Men's Singles
Men's Singles 2017 Australian Open Champion Roger Federer Runner - up Rafael Nadal Final score 6 -- 4, 3 -- 6, 6 -- 1, 3 -- 6, 6 -- 3 Details Draw 128 (16 Q / 8
WC) Seeds 32 Events Singles men women boys girls Doubles men women mixed boys girls Legends men women mixed WC Singles men women quad WC Doubles men women quad
← 2016 Australian Open 2018 →
</item 33>

<item 34>
1995 Open 13
The 1995 Open 13 was a men's Association of Tennis Professionals tennis tournament held in Marseille, France and played on indoor carpet courts. The event was
part of the World Series of the 1995 ATP Tour. It was the third edition of the tournament and was held from 6 February to 13 February 1995. Boris Becker won the
singles title.
</item 34>

<item 35>
1864 Open Championship
The 1864 Open Championship was the fifth Open Championship and was held on 16 September at Prestwick Golf Club. Tom Morris, Sr. won the championship for the
third time, by two shots from Andrew Strath. There were sixteen competitors.
</item 35>

<item 36>
New York City
The annual United States Open Tennis Championships is one of the world's four Grand Slam tennis tournaments and is held at the National Tennis Center in
Flushing Meadows-Corona Park, Queens. The New York Marathon is one of the world's largest, and the 2004–2006 events hold the top three places in the marathons
with the largest number of finishers, including 37,866 finishers in 2006. The Millrose Games is an annual track and field meet whose featured event is the
Wanamaker Mile. Boxing is also a prominent part of the city's sporting scene, with events like the Amateur Boxing Golden Gloves being held at Madison Square
Garden each year. The city is also considered the host of the Belmont Stakes, the last, longest and oldest of horse racing's Triple Crown races, held just over
the city's border at Belmont Park on the first or second Sunday of June. The city also hosted the 1932 U.S. Open golf tournament and the 1930 and 1939 PGA
Championships, and has been host city for both events several times, most notably for nearby Winged Foot Golf Club.
</item 36>

<item 37>
Ben Castle
Ben Castle (born 1973) is a British jazz musician, the younger son of television presenter and entertainer Roy Castle (1932–1994) and his wife Fiona (born
1940). He placed first in the Jazz category of the 2003 International Songwriting Competition with his song "The Heckler".
</item 37>

<item 38>
2017 Open Championship
2017 Open Championship Tournament information Dates 20 -- 23 July 2017 Location Southport, England Course (s) Royal Birkdale Golf Club Organized by The R&A Tour
(s) European Tour PGA Tour Japan Golf Tour Statistics Par 70 Length 7,156 yards (6,543 m) Field 156 players, 77 after cut Cut 145 (+ 5) Prize fund US
$10,250,000 €8,935,572 £7,890,000 (est.) Winner's share $1,845,000 €1,608,403 £1,420,000 (est.) Champion Jordan Spieth 268 (− 12) ← 2016 2018 →
</item 38>

<item 39>
Australian Open
The Australian Open is a tennis tournament held annually over the last fortnight of January in Melbourne, Australia. First held in 1905, the tournament is
chronologically the first of the four Grand Slam tennis events of the year -- the other three being the French Open, Wimbledon and the US Open. It features
men's and women's singles; men's, women's and mixed doubles and junior's championships; as well as wheelchair, legends and exhibition events. Prior to 1988 the
tournament had been played on grass courts, but since then two types of hardcourt surfaces have been used at Melbourne Park -- green coloured Rebound Ace up to
2007 and, afterwards, blue Plexicushion.
</item 39>

<item 40>
World Snooker Championship
The World Snooker Championship is the leading snooker tournament both in terms of prestige and prize money. The first championship was held in 1927 and was won
by Joe Davis. Davis won the first 15 championships before retiring from the event, undefeated, after his 1946 success. In the 1950s snooker went into a period
of decline and the championship was not held after 1952, although an unofficial championship was held until 1957. In 1964 the championship was revived on a
challenge basis and in 1969 the championship became a knock - out event again. Since 1977 it has been played at the Crucible Theatre in Sheffield, England. The
tournament is currently played over 17 days and ends on the first Monday in May. In the modern era (since 1969), the best record is that of Stephen Hendry, who
won the title seven times. Steve Davis and Ray Reardon both won six times while Ronnie O'Sullivan has won five titles. The current champion is Mark Selby, who
has won the tournament three times.
</item 40>

<item 41>
2007 Guangzhou International Women's Open
The 2007 Guangzhou International Women's Open was a tennis tournament played on outdoor hard courts. It was the 4th edition of the Guangzhou International
Women's Open, and was a Tier III event on the 2007 Sony Ericsson WTA Tour. It was held in Guangzhou, People's Republic of China, from September 24 through
September 30, 2009. Total prize money for the tournament was $175,000.
</item 41>

<item 42>
UEFA Euro 2016 Final
The UEFA Euro 2016 Final was a football match that took place on 10 July 2016 at the Stade de France in Saint - Denis, France, to determine the winners of UEFA
Euro 2016. Portugal defeated the hosts and two - time winners France 1 -- 0 after extra time, with a goal from substitute Eder, to claim its first major
tournament title. In doing so, they became the tenth nation to win the UEFA European Championship, 12 years after losing their first final at home in 2004.
France became the second host team to lose the final, after Portugal in 2004, and suffered their first defeat at a major tournament hosted in the country since
the 1960 European Nations' Cup third - place playoff against Czechoslovakia. This was the fifth European Championship final to end in a draw after 90 minutes of
play, and the second whose winners were decided by extra time, after the inaugural final in 1960.
</item 42>

<item 43>
2018 Wimbledon Championships
2018 Wimbledon Championships Date 2 -- 15 July Edition 132nd Grand Slam (ITF) Draw 128S / 64D / 48XD Prize money £34,000,000 Surface Grass Location Church Road
SW19, Wimbledon, London,
</item 43>

<item 44>
2015 Australian Open – Men's Singles
Men's Singles 2015 Australian Open Champion Novak Djokovic Runner - up Andy Murray Final score 7 -- 6, 6 -- 7, 6 -- 3, 6 -- 0 Details Draw 128 (16 Q / 8 WC)
Seeds 32 Events Singles men women boys girls Doubles men women mixed boys girls Legends men women mixed WC Singles men women quad WC Doubles men women quad ←
2014 Australian Open 2016 →
</item 44>

<item 45>
1972 Federation Cup (tennis)
The 1972 Federation Cup was the tenth edition of the most important competition between national teams in women's tennis. 31 nations participated in the
tournament, which was held at Ellis Park in Johannesburg, South Africa from 20–25 March. South Africa defeated Great Britain in the final, in what was the first
final not featuring United States or Australia, giving South Africa their first title. South Africa became the first team other than United States or Australia
to win the Fed Cup.
</item 45>

<item 46>
2016 FIFA Club World Cup
The 2016 FIFA Club World Cup (officially known as the FIFA Club World Cup Japan 2016 presented by Alibaba YunOS Auto for sponsorship reasons) was the 13th
edition of the FIFA Club World Cup, a FIFA - organised international club football tournament between the champion clubs from each of the six continental
confederations, as well as the national league champion from the host country. The tournament was hosted by Japan. Real Madrid won their second Club World Cup,
defeating hosts Kashima Antlers in the final.
</item 46>

<item 47>
Michail Antonio
Michail Gregory Antonio (born 28 March 1990) is an English professional footballer who plays as a winger for Premier League club West Ham United.
</item 47>

<item 48>
2015 Wimbledon Championships
The 2015 Wimbledon Championships was a Grand Slam tennis tournament which took place at the All England Lawn Tennis and Croquet Club in Wimbledon, London,
United Kingdom, from 29 June to 12 July 2015.
</item 48>

<item 49>
2018 U.S. Open (golf)
2018 U.S. Open Tournament information Dates June 14 -- 17, 2018 Location Shinnecock Hills, New York Course (s) Shinnecock Hills Golf Club Organized by USGA Tour
(s) PGA Tour European Tour Japan Golf Tour Statistics Par 70 Length 7,440 yards (6,800 m) Field 156 players, 67 after cut Cut 148 (+ 8) Prize fund $12,000,000
€10,244,150 Winner's share $2,160,000 €1,843,947 Champion Brooks Koepka 281 (+ 1) ← 2017 2019 →
</item 49>

<item 50>
Roger Federer
Federer has won a record eight Wimbledon titles, a joint - record six Australian Open titles, a record five consecutive US Open titles, and one French Open
title. He is one of eight men to have captured a career Grand Slam. Federer has reached a record 30 men's singles Grand Slam finals, including 10 in a row from
the 2005 Wimbledon Championships to the 2007 US Open. He reached the semifinals at 23 consecutive Grand Slam tournaments, from the 2004 Wimbledon Championships
through to the 2010 Australian Open. Federer has also won a record six ATP Finals, 27 ATP World Tour Masters 1000 titles, and a record 20 ATP World Tour 500
titles. Given these achievements, many players and analysts consider Federer the greatest tennis player of all time.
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
List of WWE Champions
The championship is generally contested in professional wrestling matches, in which participants execute scripted finishes rather than contend in direct
competition. Some reigns were held by champions using a ring name, while others use their real name. The first champion was Buddy Rogers, who won the
championship in 1963. The champion with the single longest reign is Bruno Sammartino with a reign of 2,803 days, while the record for longest combined reign is
also held by Sammartino at 4,040. The current champion is AJ Styles, who is in his second reign. He won the championship by defeating Jinder Mahal on SmackDown
in Manchester, England on November 7, 2017.
</item 52>

<item 53>
Édouard Roger-Vasselin
Édouard Roger-Vasselin (; born 28 November 1983) is a male tennis player from France. He won the men's doubles title at Roland Garros in 2014, partnering Julien
Benneteau. He is the son of 1983 French Open semifinalist Christophe Roger-Vasselin.
</item 53>

<item 54>
Ivo Werner
Ivo Werner (born 19 August 1960) is a former professional tennis player originally from Czechoslovakia who competed for both his native country as well as West
Germany. Werner, who is now a tennis coach, immigrated to West Germany in 1982 and got citizenship two years later.
</item 54>

<item 55>
Xiao Liwu
Xiao Liwu is the sixth cub born to his mother Bai Yun, and the fifth for his father Gao Gao. He has one half-sister, Hua Mei, through Bai Yun. He also has two
full brothers, Mei Sheng and Yun Zi, and two full sisters, Su Lin and Zhen Zhen. Like his full siblings, he was conceived via natural mating.
</item 55>

<item 56>
BBC Sports Personality of the Year Award
The BBC Sports Personality of the Year Award is the main award of the BBC Sports Personality of the Year ceremony, which takes place each December. The winner
is the sportsperson, judged by a public vote, to have achieved the most that year. The recipient must either be British or reside and play a significant amount
of their sport in the United Kingdom. The winner is selected by a public - vote from a pre-determined shortlist. The most recent award winner is athlete Sir Mo
Farah, who won in 2017.
</item 56>

<item 57>
British Masters
The event returned in 2015, being played at Woburn and hosted by golfer Ian Poulter. The 2016 edition was played at The Grove and hosted by Luke Donald. The
2017 tournament was played at Close House Golf Club and hosted by Lee Westwood. The 2018 tournament was played at Walton Heath Golf Club and hosted by Justin
Rose.
</item 57>

<item 58>
2010 Sony Ericsson Open – Men's Singles
Andy Roddick beat Tomáš Berdych 7–5, 6–4 to win his first Masters 1000 event since 2006. It was his second title at the Sony Ericsson Open and his second title
of 2010.
</item 58>

<item 59>
List of Grand Slam women's doubles champions
Titles Players 31 / Martina Navratilova 21 Louise Brough Clapp, Margaret Osborne duPont, Pam Shriver 19 Margaret Court 18 / / Natasha Zvereva 17 Elizabeth Ryan,
/ Gigi Fernández 16 Billie Jean King 14 Doris Hart, Serena Williams, Venus Williams 13 Darlene Hard, Martina Hingis 12 Shirley Fry Irvin, Thelma Coyne Long,
Jana Novotná 11 Sarah Palfrey Cooke, Maria Bueno 10 Nancye Wynne Bolton, Virginia Ruano Pascual 9 Helen Wills Moody, Simonne Mathieu, Rosemary Casals, Helena
Suková 8 Suzanne Lenglen, Judy Tegart Dalton, Paola Suárez 7 Juliette Atkinson, Hazel Hotchkiss Wightman, Lesley Turner Bowrey, Françoise Dürr 6 Mary Browne,
Alice Marble, Evonne Goolagong Cawley, Betty Stöve, Arantxa Sánchez Vicario, Lisa Raymond 5 Daphne Akhurst Cozens, Althea Gibson, Renée Schuurman,
</item 59>

<item 60>
1999 Wimbledon Championships – Men's Singles
Pete Sampras successfully defended his title, defeating Andre Agassi in the final, 6–3, 6–4, 7–5 to win the Gentlemen's Singles tennis title at the 1999
Wimbledon Championships. With this win, his sixth at Wimbledon, Sampras broke Björn Borg's then open era record of five Wimbledon titles, and equalled Roy
Emerson's then record of twelve Grand Slam titles. Sampras' victory over Agassi in the final is often cited as one of the greatest performances in a Wimbledon
final. However, despite his victory, Sampras lost his No. 1 ranking when the ATP rankings were updated a day later to Agassi, who in addition to his run to the
Wimbledon Final, had recently won the 1999 French Open.
</item 60>

<item 61>
You Wenhui
You Wenhui (; born October 20, 1979 in Shanghai) is a female Chinese beach volleyball player who competed in the 2004 Summer Olympics.
</item 61>

<item 62>
Phillip Buffington
Phillip Buffington (born December 27, 1986) is an American soccer player who has played for Mississippi Brilla, Dandaloo Lions FC, and Harrisburg City Islanders
professionally. He currently coaching at Jackson Academy in Mississippi. He is the older brother of infamous Liverpool fan, Will Buffington.
</item 62>

<item 63>
2011 Valencia Open 500 – Doubles
Andy Murray and Jamie Murray were the defending champions but decided to participate at Basel instead. The brothers Bob and Mike Bryan became the new champions,
defeating Eric Butorac and Jean-Julien Rojer in the final.
</item 63>

<item 64>
2015 Wimbledon Championships
Serena Williams won her sixth Wimbledon and 21st major title, defeating first - time finalist Garbiñe Muguruza in the final, 6 -- 4, 6 -- 4. She also achieved
her second non-calendar year Grand Slam after winning the 2014 US Open, 2015 Australian Open and 2015 French Open. With this win, Williams also became the
oldest woman to win a Grand Slam singles title in the Open Era at 33 years and 289 days old by 26 days, beating Martina Navratilova, who won the 1990 Wimbledon
Championships at 33 years and 263 days old.
</item 64>

<item 65>
Table tennis at the 2012 Summer Olympics – Men's singles
The men's singles table tennis event was part of the table tennis programme at the 2012 Summer Olympics in London. The event took place from Saturday 28 July to
Thursday 2 August 2012 at ExCeL London. The tournament was a single elimination tournament with a third place playoff played between the two losing
semi-finalists. In the 2008 event all three medals were won by Chinese athletes with Ma Lin taking gold.
</item 65>

<item 66>
Anton Julen
Anton Julen (20 February 1898 – August 1982) was a cross country skier from Zermatt, Switzerland who competed in military patrol at the first winter Olympics in
Chamonix in 1924. The Swiss team, which consisted of Alfred Aufdenblatten, Alfons Julen, Anton Julen and Denis Vaucher, finished first in the competition. He
was brother of Alfons Julen, and cousin of the Olympians Oswald Julen (Nordic combined) and Simon Julen (cross country skiing).
</item 66>

<item 67>
Barney Stinson
Barney has three half - siblings: James (played by Wayne Brady), from his mother's side, a gay African American who is married to a man, with whom he has an
adopted son and daughter (as revealed in the season seven episode ``The Rebound Girl ''); Carly (played by Ashley Benson), a university student from his
father's side with whom Ted has a one - night stand in`` Ring Up!'', and Jerome Jr. (JJ), from his father's side, who is 11. He also has a female cousin named
Leslie, with whom he accidentally grinds in a nightclub, as seen in the episode ``Okay Awesome ''.
</item 67>

<item 68>
2017 French Open – Women's Singles
Women's Singles 2017 French Open Champion Jeļena Ostapenko Runner - up Simona Halep Final score 4 -- 6, 6 -- 4, 6 -- 3 Events Singles men women boys girls
Doubles men women mixed boys girls Legends − 45 45 + women WC Singles men women WC Doubles men women ← 2016 French Open 2018 →
</item 68>

<item 69>
World Open (snooker)
Following Barry Hearn's takeover of the World Professional Billiards and Snooker Association, the Grand Prix was reformatted and renamed to World Open. The
event gave a chance for amateurs to play alongside professionals. The amateurs had to win 3 matches to qualify for the main draw. On 9 January 2012 it was
announced, that the World Open would be held in the next five years in Haikou on the Hainan Island. In November 2014, it was announced that the tournament would
not be held in the 2014 / 2015 season after the contract with the promoter was not renewed and a new venue was not found in time. The event returned in the 2016
/ 2017 season.
</item 69>

<item 70>
George VI
Albert assumed the regnal name "George VI" to emphasise continuity with his father and restore confidence in the monarchy. The beginning of George VI's reign
was taken up by questions surrounding his predecessor and brother, whose titles, style and position were uncertain. He had been introduced as "His Royal
Highness Prince Edward" for the abdication broadcast, but George VI felt that by abdicating and renouncing the succession Edward had lost the right to bear
royal titles, including "Royal Highness". In settling the issue, George's first act as king was to confer upon his brother the title and style "His Royal
Highness The Duke of Windsor", but the Letters Patent creating the dukedom prevented any wife or children from bearing royal styles. George VI was also forced
to buy from Edward the royal residences of Balmoral Castle and Sandringham House, as these were private properties and did not pass to George VI automatically.
Three days after his accession, on his 41st birthday, he invested his wife, the new queen consort, with the Order of the Garter.
</item 70>

<item 71>
2018 U.S. Open (golf)
The 2018 United States Open Championship was the 118th U.S. Open, held June 14 -- 17 at Shinnecock Hills Golf Club in Shinnecock Hills, New York, about eighty
miles (130 km) east of New York City on Long Island; it was the fifth time the U.S. Open was held at this course.
</item 71>

<item 72>
Adeyemo Fatai
Adeyemo Fatai is a male former table tennis player from Nigeria. From 1985 to 1994 he won several medals in singles, doubles, and team events in the African
Table Tennis Championships. He competed in men's doubles at the 1988 Summer Olympics.
</item 72>

<item 73>
2018 ACC Men's Basketball Tournament
The 2018 ACC Men's Basketball Tournament was the postseason men's basketball tournament for the Atlantic Coast Conference held at Barclays Center in Brooklyn,
New York from March 6 -- 10, 2018. It was the 65th annual edition of the tournament, and the second year in a row being held at Barclays Center. The Virginia
Cavaliers entered the tournament as the top seed, with a 17 -- 1 conference record (28 -- 2 overall) under the guidance of Tony Bennett. UVA also began the
tournament unanimously ranked No. 1 in the country in both major polls.
</item 73>

<item 74>
List of Grand Slam women's doubles champions
Althea Gibson, Renée Schuurman, Helen Gourlay Cawley, Anne Smith, Kathy Jordan, Cara Black, / Liezel Huber, Sara Errani, Roberta Vinci, Bethanie Mattek - Sands,
Lucie Šafářová
</item 74>

<item 75>
Ashley McKenzie
Ashley McKenzie (born 17 July 1989) is an English judoka competing at the men's 60 kg division. He was a member of the Great Britain Olympic Judo Team at London
2012 but was defeated in the second round by Hiroaki Hiraoka of Japan. He also appeared in, and made it to the final of "Celebrity Big Brother 10" in September
2012. In August 2018, he appeared on the first series of Celebs on the Farm.
</item 75>

<item 76>
Flavio Cipolla
Flavio Cipolla (born 20 October 1983) is a professional tennis player on the ATP Tour from Italy. He reached the second round at the French Open of 2007, where
he lost to Rafael Nadal. He reached the 3rd round of the 2008 US Open. His career high rank is No. 70, achieved on 23 April 2012.
</item 76>

<item 77>
Sanoh Thienthong
Sanoh Thienthong has graduated with a Bachelor of Laws degree from the Sripatum University. He is married with Uraiwan Thienthong, who is also a politician.
They have six children together. Among them are Sorawong Thienthong, who is an MP for Sa Kaeo and Surachat Thienthong, who is an MP for Bangkok, after having
been product manager for Thai Beverage, the producer of Beer Chang. Sanoh's nephew and niece, Thanit and Trinuch Thienthong, are both MPs for Sa Kaeo. Moreover,
Thanit serves as a Deputy Interior Minister in Yingluck Shinawatra's cabinet. Sanoh's brother Witthaya was a long-term MP for Sa Kaeo as well (since 1996, all
three Sa Kaeo seats in the House of Representatives have been controlled by members of the Thienthong family), while his sister Kwanruan was a member of the
Senate in 2006.
</item 77>

<item 78>
Czechoslovakia
Several accomplished professional tennis players including Ivan Lendl, Jan Kodeš, Miloslav Mečíř, Hana Mandlíková, Martina Hingis, Martina Navratilova, Jana
Novotna, Petra Kvitová and Daniela Hantuchová were born in Czechoslovakia.
</item 78>

<item 79>
Ribal al-Assad
Ribal al-Assad was born in Damascus, the 13th of 16 siblings. He is the son of Rifaat al-Assad and his third wife Line Al-Khayer, sister in law of the late
Saudi king Abdullah bin Abdulaziz, and is thus a member of the al-Assad family. His father, Rifaat al-Assad, a younger brother of the late President Hafez
Al-Assad, was a powerful security chief and commander of the Defense Companies, who was responsible for the 1982 Hama massacre. After attempting a coup d'état,
he and his family went into exile in France, then the UK. Ribal, at the age of 9, and his family then moved to Paris, where he continued to live until the age
of 16. At the age of 16, Ribal al-Assad began High School in New York and Houston, before attending university in Boston.
</item 79>

<item 80>
William Boleyn
Sir William Boleyn (1451 – 10 October 1505) was the son of Sir Geoffrey Boleyn, a wealthy mercer and Lord Mayor of London, and his wife, Anne Hoo. He was the
father of Thomas Boleyn, 1st Earl of Wiltshire, and the paternal grandfather of King Henry VIII's second Queen, Anne Boleyn.
</item 80>

<item 81>
The Championships, Wimbledon
In 1884, the club added Ladies' Singles and Gentlemen's Doubles competitions. Ladies' Doubles and Mixed Doubles events were added in 1913. Until 1922, the
reigning champion had to play only in the final, against whomever had won through to challenge him/her. As with the other three Major or Grand Slam events,
Wimbledon was contested by top-ranked amateur players; professional players were prohibited from participating. This changed with the advent of the open era in
1968. No British man won the singles event at Wimbledon between Fred Perry in 1936 and Andy Murray in 2013, while no British woman has won since Virginia Wade
in 1977, although Annabel Croft and Laura Robson won the Girls' Championship in 1984 and 2008 respectively. The Championship was first televised in 1937.
</item 81>

<item 82>
1992 US Open – Women's Doubles
Pam Shriver and Natasha Zvereva were the defending champions but they competed with different partners that year, Shriver with Martina Navratilova and Zvereva
with Gigi Fernández.
</item 82>

<item 83>
1990 US Open (tennis)
The 1990 US Open was a tennis tournament played on outdoor hard courts at the USTA National Tennis Center in New York City in the United States. It was the
110th edition of the US Open and was held from August 27 to September 9, 1990.
</item 83>

<item 84>
Prince Jean of Luxembourg
Prince Jean of Luxembourg (given names: "Jean Félix Marie Guillaume"; born 15 May 1957 at Betzdorf Castle), the second son of Jean, Grand Duke of Luxembourg and
Princess Joséphine-Charlotte of Belgium. He is the twin brother of Princess Margaretha. He frequently goes by the name of Jean Nassau.
</item 84>

<item 85>
Magnus Fiennes
Magnus Fiennes was born in Suffolk, England in 1965, a son of photographer Mark Fiennes and novelist Jennifer Lash. He married Maya Docik in 1995, and they have
two daughters. One of six siblings, he is brother to actors Ralph Fiennes and Joseph Fiennes, and film makers Sophie Fiennes and Martha Fiennes. Another
brother, Jacob, is a conservationist. His foster brother, Michael Emery, is an archaeologist.
</item 85>

<item 86>
Major League Baseball All-Star Game Most Valuable Player Award
and Ken Griffey Jr.), and another were brothers (Roberto Alomar and Sandy Alomar, Jr.). Mike Trout of the Los Angeles Angels of Anaheim became the first player
ever to win the MVP award in back - to - back years in the 86 - year history of the MLB All - Star Game when he accomplished the feat in both 2014 and 2015.
Alex Bregman of the Houston Astros is the most recent MLB All - Star Game MVP, winning the award in 2018. Only six players have won the MVP award in the only
All - Star Game in which they appeared; LaMarr Hoyt, Bo Jackson, J.D. Drew, Melky Cabrera, Eric Hosmer, and Alex Bregman.
</item 86>

<item 87>
The Championships, Wimbledon
In 1884, the club added Ladies' Singles and Gentlemen's Doubles competitions. Ladies' Doubles and Mixed Doubles events were added in 1913. Until 1922, the
reigning champion had to play only in the final, against whomever had won through to challenge him / her. As with the other three Major or Grand Slam events,
Wimbledon was contested by top - ranked amateur players, professional players were prohibited from participating. This changed with the advent of the open era
in 1968. No British man won the singles event at Wimbledon between Fred Perry in 1936 and Andy Murray in 2013, while no British woman has won since Virginia
Wade in 1977, although Annabel Croft and Laura Robson won the Girls' Championship in 1984 and 2008 respectively. The Championship was first televised in 1937.
</item 87>

<item 88>
Jamie Gold
Jamie M. Gold (born August 25, 1969) is an American television producer, a talent agent, and poker player, based in Malibu, California. He is known for winning
the 2006 World Series of Poker (WSOP) Main Event and currently divides his time between his activities as president of production for the entertainment company,
Buzznation and poker competition, primarily major tournaments. His 2006 WSOP victory is the fourth largest single payout in poker tournament history.
</item 88>

<item 89>
2018 French Open – Men's Singles
Men's Singles 2018 French Open Champion Rafael Nadal Runner - up Dominic Thiem Final score 6 -- 4, 6 -- 3, 6 -- 2 Details Draw 128 (16 Q / 8 WC) Seeds 32 Events
Singles men women boys girls Doubles men women mixed boys girls Legends − 45 45 + women WC Singles men women WC Doubles men women ← 2017 French Open 2019 →
</item 89>

<item 90>
2017 Wimbledon Championships – Men's Singles
Roger Federer achieved his record eighth Wimbledon and 19th Grand Slam men's singles title, defeating Marin Čilić in the final, 6 -- 3, 6 -- 1, 6 -- 4. Federer
thus became the only male player to win the Wimbledon singles title eight times, as well as only the second man in the Open era, after Björn Borg in 1976, to
win Wimbledon without losing a set. This was Federer's 70th appearance at a Grand Slam, tying the record for male players and a record - breaking 11th men's
singles final at the same Grand Slam tournament. In addition, by virtue of his third - round win over Mischa Zverev, Federer won his 317th Grand Slam singles
match, surpassing Serena Williams' record of 316 match wins and giving him the all - time record for the most Grand Slam singles wins by any player, male or
female. The tournament marked the fifth time that Nadal and Federer won the French Open and Wimbledon respectively in the same year.
</item 90>

<item 91>
Vasik Rajlich
Vasik Rajlich (born 1971 in Cleveland, Ohio) is an International Master in chess and the author of Rybka, previously one of the strongest chess playing programs
in the world. Rajlich is a dual Czechoslovakian-American citizen by birth; he was born in the United States of America to Czech parents, at that time graduate
students, but grew up in Prague. He later spent years in the United States as a student, graduating from MIT.
</item 91>

<item 92>
2018 US Open – Men's Singles
Men's Singles 2018 US Open Champion Novak Djokovic Runner - up Juan Martín del Potro Final score 6 -- 3, 7 -- 6, 6 -- 3 Details Draw 128 (16 Q / 8 WC) Seeds 32
Events Singles men women boys girls Doubles men women mixed boys girls Legends men women mixed WC Singles men women quad WC Doubles men women quad ← 2017 US
Open 2019 →
</item 92>

<item 93>
Sheridan Snyder Tennis Center
The Sheridan Snyder Tennis Center at the University of Virginia opened in 1997 right next to Memorial Gymnasium. The 13-court facility showcases Virginia's
men's and women's tennis teams.
</item 93>

<item 94>
2018 Wimbledon Championships
000,000 Surface Grass Location Church Road SW19, Wimbledon, London, United Kingdom Venue All England Lawn Tennis and Croquet Club Champions Men's Singles Novak
Djokovic Women's Singles Angelique Kerber Men's Doubles Mike Bryan / Jack Sock Women's Doubles Barbora Krejčíková / Kateřina Siniaková Mixed Doubles Alexander
Peya / Nicole Melichar Boys' Singles Tseng Chun - hsin Girls' Singles Iga Świątek Boys' Doubles Yankı Erel / Otto Virtanen Girls' Doubles Wang Xinyu / Wang Xiyu
Gentlemen's Invitation Doubles Tommy Haas / Mark Philippoussis Ladies' Invitation Doubles Kim Clijsters / Rennae Stubbs Senior Gentlemen's Invitation Doubles
Jonas Björkman / Todd Woodbridge Wheelchair Men's Singles Stefan Olsson Wheelchair Women's Singles Diede de Groot Wheelchair Men's Doubles Alfie Hewett / Gordon
Reid Wheelchair Women's Doubles Diede de Groot / Yui Kamiji Wheelchair Quad Doubles Andrew Lapthorne / David Wagner ← 2017 Wimbledon Championships 2019 →
</item 94>

<item 95>
Table tennis at the 2012 Summer Paralympics
Table tennis at the 2012 Summer Paralympics in London took place from Thursday 30 August to Saturday 8 September 2012 at ExCeL Exhibition Centre. 276 athletes,
174 men and 102 women, competed in 29 events. Table tennis events have been held at the Paralympics since the first Games in Rome in 1960.
</item 95>

<item 96>
Zhu Qinan
Zhu Qinan (; born November 15, 1984 in Wenzhou, Zhejiang) is a male Chinese sport shooter. He won the gold medal at the 2004 Athens Olympics in the Men's 10 m
Air Rifle event and a silver medal at the 2008 Beijing Olympics in the Men's 10 m Air Rifle event. Zhu currently is studying at Zhejiang University.
</item 96>

<item 97>
Mahmoud Karim
Mahmoud el Karim (1916–1999) was a squash player from Egypt. He won the British Open men's title four consecutive times from 1947–1950.
</item 97>

<item 98>
UEFA Men's Player of the Year Award
Year Player Club UEFA Best Player in Europe Award 2010 -- 11 Lionel Messi Barcelona 2011 -- 12 Andrés Iniesta Barcelona 2012 -- 13 Franck Ribéry Bayern Munich
2013 -- 14 Cristiano Ronaldo Real Madrid 2014 -- 15 Lionel Messi Barcelona 2015 -- 16 Cristiano Ronaldo Real Madrid UEFA Men's Player of the Year Award 2016 --
17 Cristiano Ronaldo Real Madrid
</item 98>

<item 99>
Andy Roddick
In 2015, Roddick played for the Austin Aces in World Team Tennis. This was his eighth season in World Team Tennis and the fifth team for which he has played. He
was also the 2015 Champion of the QQQ Champions Series; a feat that he repeated again in 2017.
</item 99>

<item 100>
List of How I Met Your Mother characters
Played by Wayne Brady, James is Barney's gay African - American half - brother; they are very alike and act as each other's ``wingmen ''. This changes when
James meets Tom, his future husband. Barney tries to stop his brother from marrying but changes his mind when he learns that they are adopting a baby. James
marries Tom and they have a son named Eli. In the season 6 episode`` Cleaning House,'' James finds out his father is Sam Gibbs after he and Barney discover an
unsent letter that their mother Loretta addressed to him. At the end of ``The Rebound Girl '', it is revealed that James and Tom have adopted an infant daughter
named Sadie. In`` Coming Back'', James announces that he is getting a divorce after Tom discovered him cheating. Robin wins James' wedding ring in ``The Poker
Game ''and refuses to give it back because James has been saying that she and Barney should not get married. Barney initially stands by his brother, but then
realizes that James' selfishness is what caused his own marriage to fail.
</item 100>
=== END ITEM id=61995b22dd2d9797 ===
