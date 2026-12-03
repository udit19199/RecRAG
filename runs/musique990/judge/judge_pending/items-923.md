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

=== ITEM id=acdd58d6afd43f85 ===
Gold sentences and facts:
Sentence 0: The Black Saint and the Sinner Lady is a studio album by American jazz musician Charles Mingus, released on Impulse! Records in 1963. The album consists of a single continuous composition—partially written as a ballet—divided into four tracks and six movements.
  Fact 0.0: The Black Saint and the Sinner Lady is a studio album by American jazz musician Charles Mingus.
  Fact 0.1: The Black Saint and the Sinner Lady was released on Impulse! Records in 1963.
  Fact 0.2: The album consists of a single continuous composition.
  Fact 0.3: The composition was partially written as a ballet.
  Fact 0.4: The composition is divided into four tracks and six movements.
Sentence 1: After a hiatus of eleven years, the race was revived by the Verizon IndyCar Series in 2016. It was held on Saturday night under the lights. Long considered a popular Indy car track, Phoenix has a rich history of open wheel races, including a spectacular crash involving Johnny Rutherford (1980), and the final career victory for Indy legend Mario Andretti (1993).
  Fact 1.0: After a hiatus of eleven years, the race was revived by the Verizon IndyCar Series in 2016.
  Fact 1.1: The race was held on Saturday night under the lights.
  Fact 1.2: Phoenix is long considered a popular Indy car track.
  Fact 1.3: Phoenix has a rich history of open wheel races.
  Fact 1.4: Phoenix's open wheel history includes a spectacular crash involving Johnny Rutherford (1980).
  Fact 1.5: Phoenix's open wheel history includes the final career victory for Indy legend Mario Andretti (1993).
Sentence 2: Charles Mingus was born in Nogales, Arizona. His father, Charles Mingus Sr., was a sergeant in the U.S. Army. Mingus was largely raised in the Watts area of Los Angeles. His maternal grandfather was a Chinese British subject from Hong Kong, and his maternal grandmother was an African-American from the southern United States. Mingus was the third great-grandson of the family's founding patriarch who was, by most accounts, a German immigrant. His ancestors included German American, African American, and Native American.
  Fact 2.0: Charles Mingus was born in Nogales, Arizona.
  Fact 2.1: Charles Mingus's father, Charles Mingus Sr., was a sergeant in the U.S. Army.
  Fact 2.2: Charles Mingus was largely raised in the Watts area of Los Angeles.
  Fact 2.3: Charles Mingus's maternal grandfather was a Chinese British subject from Hong Kong.
  Fact 2.4: Charles Mingus's maternal grandmother was an African-American from the southern United States.
  Fact 2.5: Charles Mingus was the third great-grandson of the family's founding patriarch.
  Fact 2.6: By most accounts, the family's founding patriarch was a German immigrant.
  Fact 2.7: Charles Mingus's ancestors included German American, African American, and Native American people.
Sentence 3: Tucson (/ˈtuːsɒn/ /tuːˈsɒn/) is a city and the county seat of Pima County, Arizona, United States, and home to the University of Arizona. The 2010 United States Census put the population at 520,116, while the 2013 estimated population of the entire Tucson metropolitan statistical area (MSA) was 996,544. The Tucson MSA forms part of the larger Tucson-Nogales combined statistical area (CSA), with a total population of 980,263 as of the 2010 Census. Tucson is the second-largest populated city in Arizona behind Phoenix, both of which anchor the Arizona Sun Corridor. The city is  located 108 miles (174 km) southeast of Phoenix and 60 mi (97 km) north of the U.S.-Mexico border. Tucson is the 33rd largest city and the 59th largest metropolitan area in the United States. Roughly 150 Tucson companies are involved in the design and manufacture of optics and optoelectronics systems, earning Tucson the nickname Optics Valley.
  Fact 3.0: Tucson is a city and the county seat of Pima County, Arizona, United States.
  Fact 3.1: Tucson is home to the University of Arizona.
  Fact 3.2: The 2010 United States Census put Tucson's population at 520,116.
  Fact 3.3: The 2013 estimated population of the entire Tucson metropolitan statistical area (MSA) was 996,544.
  Fact 3.4: The Tucson MSA forms part of the larger Tucson-Nogales combined statistical area (CSA).
  Fact 3.5: The Tucson-Nogales CSA had a total population of 980,263 as of the 2010 Census.
  Fact 3.6: Tucson is the second-largest populated city in Arizona, behind Phoenix.
  Fact 3.7: Tucson and Phoenix both anchor the Arizona Sun Corridor.
  Fact 3.8: Tucson is located 108 miles (174 km) southeast of Phoenix.
  Fact 3.9: Tucson is located 60 mi (97 km) north of the U.S.-Mexico border.
  Fact 3.10: Tucson is the 33rd largest city in the United States.
  Fact 3.11: Tucson is the 59th largest metropolitan area in the United States.
  Fact 3.12: Roughly 150 Tucson companies are involved in the design and manufacture of optics and optoelectronics systems.
  Fact 3.13: Tucson is nicknamed Optics Valley.

Retrieved items:
<item 1>
The Race Race
The Race Race was a 2008 radio show on Australia-wide radio station Triple J by Australian comedian team The Chaser. It was hosted by Chaser members Craig
Reucassel and Chris Taylor, with guest appearances from fellow Chaser member Chas Licciardello. The show directly commented on the 2008 United States
presidential election.
</item 1>

<item 2>
RuPaul's Drag Race (season 6)
RuPaul's Drag Race Season 6 Broadcast from February 24 (2014 - 02 - 24) -- May 19, 2014 (2014 - 05 - 19) Judges RuPaul Michelle Visage Santino Rice Host (s)
RuPaul Broadcaster Logo Competitors 14 Winner Bianca Del Rio Origin New York, NY Runner - up Adore Delano Courtney Act Chronology ◀ Season 6 ▶
</item 2>

<item 3>
The Black Saint and the Sinner Lady
The Black Saint and the Sinner Lady is a studio album by American jazz musician Charles Mingus, released on Impulse! Records in 1963. The album consists of a
single continuous composition—partially written as a ballet—divided into four tracks and six movements.
</item 3>

<item 4>
2018 Indianapolis 500
On a restart on 194, Oriol Servià, Stefan Wilson, and Jack Harvey were all attempting to stretch their fuel to the finish, gambling on a late caution, and a
possible surprise victory. However, with four laps to go, both Wilson and Harvey were forced to pit for fuel, as was Servià a lap later. Will Power took the
lead and cruised to victory, having led 59 laps. Polesitter Ed Carpenter led 65 laps and finished second, his best - career Indy finish. 2016 winner Alexander
Rossi had an outstanding charge from 32nd to 4th, leading one lap during the race. Power became the first driver to win both the IndyCar Grand Prix and the
Indianapolis 500, as well as the first driver to sweep both in the same year.
</item 4>

<item 5>
Las Cruces, New Mexico
Las Cruces, also known as ``The City of the Crosses '', is the seat of Doña Ana County, New Mexico, United States. As of the 2010 census the population was
97,618, and in 2015 the estimated population was 101,643, making it the second largest city in the state, after Albuquerque. Las Cruces is the largest city in
both Doña Ana County and southern New Mexico. The Las Cruces metropolitan area had an estimated population of 213,676 in 2014. It is the principal city of a
metropolitan statistical area which encompasses all of Doña Ana County and is part of the larger El Paso -- Las Cruces combined statistical area.
</item 5>

<item 6>
Jim Cornelison
James Cornelison (born June 20, 1964) is a professional singer who sings ``The Star - Spangled Banner ''and`` O Canada'' at the beginning of home games for the
Chicago Blackhawks and he is accompanied by organist Frank Pellico. Cornelison started singing the anthem for the Blackhawks part - time in 1996; he has been
singing the national anthem for the Blackhawks full - time since 2007. He has also performed the anthem before Chicago Bears home games at Soldier Field during
the 2010 - 11 NFL playoffs, as well as the 2011 season opener against the Atlanta Falcons, which fell on the tenth anniversary of the September 11 attacks.
</item 6>

<item 7>
2002 Brazilian Grand Prix
The 2002 Brazilian Grand Prix (formally the XXXI Grande Prêmio Marlboro do Brasil) was a Formula One motor race held on 31 March 2002 at the Autódromo José
Carlos Pace, São Paulo, Brazil. It was the third round of the 2002 Formula One season and the thirty-first Brazilian Grand Prix. The 71-lap race was won by
Ferrari driver Michael Schumacher after starting from the second position. Ralf Schumacher finished second for the Williams team with David Coulthard third in a
McLaren.
</item 7>

<item 8>
Super Bowl XLVII halftime show
The Super Bowl XLVII halftime show occurred on February 3, 2013 at the Mercedes - Benz Superdome in New Orleans as part of Super Bowl XLVII and featured
American entertainer Beyoncé with special guests Kelly Rowland and Michelle Williams from Destiny's Child. The show was produced by Ricky Kirshner and directed
by Hamish Hamilton. It received acclaim from music critics who commented that Beyoncé once more proved her abilities during live performances. It became the
then second most watched show in Super Bowl history by garnering 110.8 million viewers. The performance, and the stadium blackout that followed, generated more
than 299,000 tweets per minute, making it the then second most tweeted moment in the history of Twitter. This would be the first Pepsi sponsored halftime show
since Prince's performance in Super Bowl XLI.
</item 8>

<item 9>
The Saint in New York (film)
The Saint in New York is an American 1938 crime film, directed by Ben Holmes and adapted from Leslie Charteris's novel of the same name by Charles Kaufman and
Mortimer Offner. After a police lieutenant is killed, the New York Police Department enlists gentleman criminal Simon Templar to fight criminal elements in the
city.
</item 9>

<item 10>
WNDE
WNDE (1260 AM) is a Sports formatted broadcast radio station licensed to Indianapolis, Indiana, serving the Indianapolis metropolitan area. The station, which
began broadcasting in 1924, is owned and operated by iHeartMedia. The WNDE broadcast license is held by Capstar TX LLC.
</item 10>

<item 11>
Madonna (entertainer)
In 2012, Madonna performed at Super Bowl XLVI halftime show, visualized by Cirque Du Soleil and Jamie King and featured special guests LMFAO, Nicki Minaj,
M.I.A. and Cee Lo Green. It became the then most-watched Super Bowl halftime show in history with 114 million viewers, higher than the game itself. It was also
revealed that the singer had signed a three-album deal with Interscope Records, who would act as the distributor in partnership with her 360 deal with Live
Nation. Her twelfth studio album, MDNA, was released in March 2012 and saw collaboration with various producers, most notably with William Orbit again and
Martin Solveig. The album was well received by music critics, with Priya Elan from NME calling it "a ridiculously enjoyable romp", citing its "psychotic,
soul-bearing stuff" as "some of the most visceral stuff she's ever done." MDNA debuted at number one on the Billboard 200 and many other countries worldwide.
Madonna surpassed Elvis Presley's record for the most number-one album by a solo artist in the UK.
</item 11>

<item 12>
Atlantic City, New Jersey
At the 2010 United States Census, there were 39,558 people, 15,504 households, and 8,558 families residing in the city. The population density was 3,680.8 per
square mile (1,421.2/km2). There were 20,013 housing units at an average density of 1,862.2 per square mile (719.0/km2). The racial makeup of the city was
26.65% (10,543) White, 38.29% (15,148) Black or African American, 0.61% (242) Native American, 15.55% (6,153) Asian, 0.05% (18) Pacific Islander, 14.03% (5,549)
from other races, and 4.82% (1,905) from two or more races. Hispanics or Latinos of any race were 30.45% (12,044) of the population.
</item 12>

<item 13>
Exhibition game
Various auto racing organizations hold exhibition events; these events usually award no championship points to participants, but they do offer prize money to
participants. The NASCAR Sprint Cup Series holds two exhibition events annually - the Sprint Unlimited, held at Daytona International Speedway at the start of
the season, and the NASCAR Sprint All-Star Race, held at Charlotte Motor Speedway midway through the season. Both events carry a hefty purse of over USD
$1,000,000. NASCAR has also held exhibition races at Suzuka Circuit and Twin Ring Motegi in Japan and Calder Park Thunderdome in Australia.
</item 13>

<item 14>
San Diego
The city had a population of 1,307,402 according to the 2010 census, distributed over a land area of 372.1 square miles (963.7 km2). The urban area of San Diego
extends beyond the administrative city limits and had a total population of 2,956,746, making it the third-largest urban area in the state, after that of the
Los Angeles metropolitan area and San Francisco metropolitan area. They, along with the Riverside–San Bernardino, form those metropolitan areas in California
larger than the San Diego metropolitan area, with a total population of 3,095,313 at the 2010 census.
</item 14>

<item 15>
Kingpin (Tinsley Ellis album)
Kingpin is a 2000 blues album by Tinsley Ellis. It was recorded at Ocean Way by David Z (also the producer) who also mixed at Javelina Recording Studio (both in
Nashville, Tennessee) for Supersonic Productions. It was mastered by George Marino at Sterling Sound New York. Tinsley wrote/co-wrote three of the songs.
</item 15>

<item 16>
Cleveland Indians
The Cleveland Indians are an American professional baseball team based in Cleveland, Ohio. The Indians compete in Major League Baseball (MLB) as a member club
of the American League (AL) Central division. Since , they have played at Progressive Field. The team's spring training facility is at Goodyear Ballpark in
Goodyear, Arizona. Since their establishment as a major league franchise in 1901, the Indians have won two World Series championships: in 1920 and 1948, along
with 10 Central Division titles and six American League pennants. The Indians' current World Series championship drought is the longest active drought among all
30 current Major League teams.
</item 16>

<item 17>
America's Got Talent
During seasons one through six (2006 -- 11), the live shows were filmed at Stage 36 of CBS Television City in Los Angeles. In season seven (2012), the live
shows were held at the New Jersey Performing Arts Center in Newark. From seasons eight through ten (2013 -- 15), live performances were held at Radio City Music
Hall in New York. From season eleven (2016) onwards the live shows are being held at the Dolby Theatre.
</item 17>

<item 18>
1967 Italian Grand Prix
This race is considered one of Jim Clark's greatest performances in Formula One. He led the race until lap 12 when he picked up a puncture and lost an entire
lap. He then spent the next 48 laps recovering through the field, taking the lead on lap 60, and pulled away. But on the final lap, a faulty fuel pump allowed
Jack Brabham and Surtees to pass the Scotsman and finish first and second, with Surtees ahead by less than a car length at the line. This was the second victory
for the Honda F1 team, and the last for the factory team until Jenson Button won the 2006 Hungarian Grand Prix. Some fans and journalists still consider this
race to be, in terms of race action and excitement, the greatest Grand Prix of all time.
</item 18>

<item 19>
Desert Diamond West Valley Phoenix Grand Prix
After a hiatus of eleven years, the race was revived by the Verizon IndyCar Series in 2016. It was held on Saturday night under the lights. Long considered a
popular Indy car track, Phoenix has a rich history of open wheel races, including a spectacular crash involving Johnny Rutherford (1980), and the final career
victory for Indy legend Mario Andretti (1993).
</item 19>

<item 20>
Monroe City, Indiana
Monroe City is a town in Harrison Township, Knox County, Indiana, United States. The population was 545 at the 2010 census.
</item 20>

<item 21>
San Diego
With an estimated population of 1,381,069 as of July 1, 2014, San Diego is the eighth-largest city in the United States and second-largest in California. It is
part of the San Diego–Tijuana conurbation, the second-largest transborder agglomeration between the US and a bordering country after Detroit–Windsor, with a
population of 4,922,723 people. San Diego is the birthplace of California and is known for its mild year-round climate, natural deep-water harbor, extensive
beaches, long association with the United States Navy and recent emergence as a healthcare and biotechnology development center.
</item 21>

<item 22>
Amanda Cinalli
Amanda Cinalli (born May 10, 1986, in Cleveland, Ohio) is an American soccer forward who played for Atlanta Beat of Women's Professional Soccer, Chicago Red
Stars in Women's Premier Soccer League Elite and was a member of the United States U-23 women's national soccer team. She attended Laurel School in Shaker
Heights, Ohio, and Notre Dame University
</item 22>

<item 23>
Detroit
While Blacks/African-Americans comprised only 13 percent of Michigan's population in 2010, they made up nearly 82 percent of Detroit's population. The next
largest population groups were Whites, at 10 percent, and Hispanics, at 6 percent. According to the 2010 Census, segregation in Detroit has decreased in
absolute and in relative terms. In the first decade of the 21st century, about two-thirds of the total black population in metropolitan area resided within the
city limits of Detroit. The number of integrated neighborhoods has increased from 100 in 2000 to 204 in 2010. The city has also moved down the ranking, from
number one most segregated to number four. A 2011 op-ed in The New York Times attributed the decreased segregation rating to the overall exodus from the city,
cautioning that these areas may soon become more segregated. This pattern already happened in the 1970s, when apparent integration was actually a precursor to
white flight and resegregation. Over a 60-year period, white flight occurred in the city.
</item 23>

<item 24>
São Paulo Gay Pride Parade
São Paulo LGBTQ Pride Parade () is an annual gay pride parade that has taken place in Avenida Paulista, in the city of São Paulo, Brazil, since 1997. It is
South America’s largest Pride parade, and is listed by Guinness World Records as the biggest pride parade in the world starting in 2006 with 2.5 million people.
They broke the Guinness record in 2009 with four million attendees. They have kept the title from 2006 to at least 2016. They had five million attendants in
2017. As of 2019 it has three to five million each year. In 2010, the city hall of São Paulo invested 1 million reais in the parade. The event is the second
largest of the city, after only Formula One. According to the LGBT app Grindr, the gay parade of the city was elected the best in the world.
</item 24>

<item 25>
San Diego
As of the Census of 2010, there were 1,307,402 people living in the city of San Diego. That represents a population increase of just under 7% from the 1,223,400
people, 450,691 households, and 271,315 families reported in 2000. The estimated city population in 2009 was 1,306,300. The population density was 3,771.9
people per square mile (1,456.4/km2). The racial makeup of San Diego was 45.1% White, 6.7% African American, 0.6% Native American, 15.9% Asian (5.9% Filipino,
2.7% Chinese, 2.5% Vietnamese, 1.3% Indian, 1.0% Korean, 0.7% Japanese, 0.4% Laotian, 0.3% Cambodian, 0.1% Thai).
</item 25>

<item 26>
New York City
The annual United States Open Tennis Championships is one of the world's four Grand Slam tennis tournaments and is held at the National Tennis Center in
Flushing Meadows-Corona Park, Queens. The New York Marathon is one of the world's largest, and the 2004–2006 events hold the top three places in the marathons
with the largest number of finishers, including 37,866 finishers in 2006. The Millrose Games is an annual track and field meet whose featured event is the
Wanamaker Mile. Boxing is also a prominent part of the city's sporting scene, with events like the Amateur Boxing Golden Gloves being held at Madison Square
Garden each year. The city is also considered the host of the Belmont Stakes, the last, longest and oldest of horse racing's Triple Crown races, held just over
the city's border at Belmont Park on the first or second Sunday of June. The city also hosted the 1932 U.S. Open golf tournament and the 1930 and 1939 PGA
Championships, and has been host city for both events several times, most notably for nearby Winged Foot Golf Club.
</item 26>

<item 27>
Logan Gomez
Logan Gomez (born December 16, 1988) is an American race car driver from Crown Point, Indiana who most notably competed in the Firestone Indy Lights Series
(formerly the Indy Pro Series).
</item 27>

<item 28>
Richmond, Virginia
Auto racing is also popular in the area. The Richmond International Raceway (RIR) has hosted NASCAR Sprint Cup races since 1953, as well as the Capital City 400
from 1962 − 1980. RIR also hosted IndyCar's Suntrust Indy Challenge from 2001 − 2009. Another track, Southside Speedway, has operated since 1959 and sits just
southwest of Richmond in Chesterfield County. This .333-mile (0.536 km) oval short-track has become known as the "Toughest Track in the South" and "The Action
Track", and features weekly stock car racing on Friday nights. Southside Speedway has acted as the breeding grounds for many past NASCAR legends including
Richard Petty, Bobby Allison and Darrell Waltrip, and claims to be the home track of NASCAR superstar Denny Hamlin.
</item 28>

<item 29>
Roncalli High School (Indiana)
Roncalli High School is a Catholic high school located in Indianapolis, Indiana. It is located on the south side of Indianapolis and run by the Roman Catholic
Archdiocese of Indianapolis. Roncalli is named for Pope John XXIII, Angelo Giuseppe Roncalli.
</item 29>

<item 30>
2015 Brazilian Grand Prix
The 2015 Brazilian Grand Prix (formally known as the Formula 1 Grande Prêmio Petrobras do Brasil 2015) was a Formula One motor race held at the Autódromo José
Carlos Pace in São Paulo, Brazil on 15 November 2015. It was the eighteenth race of the 2015 FIA Formula One World Championship, and marked the 44th running of
the Brazilian Grand Prix as a round of the World Championship since its inception in .
</item 30>

<item 31>
Van Cleve Opera House
The Van Cleve Opera House was an opera house located in Hartford City, Indiana in the United States. It opened in 1882. As of 1884 it was claimed to be able to
seat 700 people, but in 1902 it was seating 450 patrons. The opera house featured minstrel works, including around 1902, when "Mr. Mikado" by Frank Dumont was
performed. The opera house also hosted academic lectures.
</item 31>

<item 32>
Indiana
Indiana  (listen) is a U.S. state in the Midwestern and Great Lakes regions of North America. Indiana is the 38th-largest by area and the 17th-most populous of
the 50 United States. Its capital and largest city is Indianapolis. Indiana was admitted to the United States as the 19th U.S. state on December 11, 1816.
Indiana borders Lake Michigan to the northwest, Michigan to the north, Ohio to the east, Kentucky to the south and southeast, and Illinois to the west.
</item 32>

<item 33>
Detroit
Detroit (/dᵻˈtrɔɪt/) is the most populous city in the U.S. state of Michigan, the fourth-largest city in the Midwest and the largest city on the United
States–Canada border. It is the seat of Wayne County, the most populous county in the state. Detroit's metropolitan area, known as Metro Detroit, is home to 5.3
million people, making it the fourteenth-most populous metropolitan area in the United States and the second-largest in the Midwestern United States (behind
Chicago). It is a major port on the Detroit River, a strait that connects the Great Lakes system to the Saint Lawrence Seaway. The City of Detroit anchors the
second-largest economic region in the Midwest, behind Chicago, and the thirteenth-largest in the United States.
</item 33>

<item 34>
1963 NCAA University Division Basketball Tournament
Loyola University Chicago, coached by George Ireland, won the national title with a 60 -- 58 overtime victory in the final game, over the University of
Cincinnati, coached by Ed Jucker. Art Heyman, of Duke University, was named the tournament's Most Outstanding Player. This tournament marked the last time that
a city was host to two straight Final Fours.
</item 34>

<item 35>
Jeff Altenburg
Jeff Altenburg is a professional race car driver born in the USA. He has won sixteen national championships in both amateur and professional racing.
</item 35>

<item 36>
Tucson, Arizona
Tracks include Tucson Raceway Park and Rillito Downs. Tucson Raceway Park hosts NASCAR-sanctioned auto racing events and is one of only two asphalt short tracks
in Arizona. Rillito Downs is an in-town destination on weekends in January and February each year. This historic track held the first organized quarter horse
races in the world, and they are still racing there. The racetrack is threatened by development. The Moltacqua racetrack, was another historic horse racetrack
located on what is now Sabino Canyon Road and Vactor Ranch Trail, but it no longer exists.
</item 36>

<item 37>
Melbourne
The city previously held the nation's premier long distance swimming event the annual Race to Prince's Bridge, in the Yarra River.
</item 37>

<item 38>
San Diego
0.5% Pacific Islander (0.2% Guamanian, 0.1% Samoan, 0.1% Native Hawaiian), 12.3% from other races, and 5.1% from two or more races. The ethnic makeup of the
city was 28.8% Hispanic or Latino (of any race); 24.9% of the total population were Mexican American, and 0.6% were Puerto Rican.
</item 38>

<item 39>
American Idol
The American Idol Songwriter contest was also held this season. From ten of the most popular submissions, each of the final two contestants chose a song to
perform, although neither of their selections was used as the "coronation song". The winning song, "The Time of My Life", was recorded by David Cook and
released on May 22, 2008.
</item 39>

<item 40>
American Idol
David Archuleta's performance of John Lennon's "Imagine" was considered by many as one of the best of the season. Jennifer Lopez, who was brought in as a judge
in season ten, called it a beautiful song-moment that she will never forget. Jason Castro's semi-final performance of "Hallelujah" also received considerable
attention, and it propelled Jeff Buckley's version of the song to the top of the Billboard digital song chart. This was the first season in which contestants'
recordings were released onto iTunes after their performances, and although sales information was not released so as not to prejudice the contest, leaked
information indicated that contestants' songs frequently reached the top of iTunes sales charts.
</item 40>

<item 41>
1963 Mexican Grand Prix
Jim Clark dominated the race from pole position, a time that was 1.7 seconds faster than anybody else. Mexico was considered one of his most successful venues.
His fastest lap of the race eclipsed his pole time by 0.7 seconds, and he lapped the entire field except for second and third behind him. He would eventually
score a total of five pole positions, four fastest laps and three victories at the venue in his Formula One career. This was also his sixth win, his sixth
fastest lap, and his sixth pole position of the nine races completed in 1963.
</item 41>

<item 42>
Race with the Devil
Race with the Devil is a 1975 American action horror film directed by Jack Starrett, written by Wes Bishop and Lee Frost, and starring Peter Fonda, Warren
Oates, Loretta Swit, and Lara Parker. This was the second of three films Fonda and Oates would star in together ("The Hired Hand" (1971) was their first, and
"92 in the Shade" (1975) was their third). "Race with the Devil" is a hybrid of the horror, action, and car chase genres.
</item 42>

<item 43>
The Tattooed Stranger
The Tattooed Stranger is a 1950 American crime film noir shot on location in New York City, directed by Edward Montagne, and starring John Miles, Patricia Barry
(listed as Patricia White in the credits), Walter Kinsella and Frank Tweddell. The picture was one of the first films featuring Jack Lord, who went on to star
in the television series "Hawaii Five-O". It was John Miles' final film appearance.
</item 43>

<item 44>
Black people
Though Brazilians of at least partial African heritage make up a large percentage of the population, few blacks have been elected as politicians. The city of
Salvador, Bahia, for instance, is 80% people of color, but voters have not elected a mayor of color. Journalists like to say that US cities with black
majorities, such as Detroit and New Orleans, have not elected white mayors since after the civil rights movement, when the Voting Rights Act of 1965 protected
the franchise for minorities, and blacks in the South regained the power to vote for the first time since the turn of the 20th century. New Orleans elected its
first black mayor in the 1970s. New Orleans elected a white mayor after the widescale disruption and damage of Hurricane Katrina in 2005.
</item 44>

<item 45>
Loco (Enrique Iglesias song)
"Loco" is the lead Spanish single and overall second single from Enrique Iglesias's album, "Sex and Love". The single features American singer Romeo Santos.
This is Iglesias' second bachata song after "Cuando Me Enamoro". A banda version of the song was recorded which features Mexican singer Roberto Tapia. Another
version of the song featuring Spanish singer India Martínez was released on iTunes on 17 December 2013. At the Latin Grammy Awards of 2014, the song received a
nomination for Best Tropical Song.
</item 45>

<item 46>
American Idol
Phillips became the winner, beating Sanchez. Prior to the announcement of the winner, season five finalist Ace Young proposed marriage to season three runner-up
Diana DeGarmo on stage – which she accepted.
</item 46>

<item 47>
State fair
The largest attendance at a state fair in the USA is in Texas attracting an estimated 2,000,000 people annually. The largest average per day attendance is at
the Minnesota State Fair averaging just under 200,000 people per day.
</item 47>

<item 48>
American Idol
Nick Fradiani won the season, defeating Clark Beckham. By winning, Fradiani became the first winner from the Northeast region. Fradiani released "Beautiful
Life" as his coronation single while Beckham released "Champion". Jax, the third place finalist, also released a single called "Forcefield".
</item 48>

<item 49>
Daytona International Speedway
On January 22, 2013, the track unveiled artist depictions of a renovated speedway. On July 5, 2013, ground was broken on the project that removed backstretch
seating and completely redevelop the frontstretch seating. The renovation to the speedway was constructed by Design - Builder Barton Malow Company in
partnership with Rossetti Architects. The project, named ``Daytona Rising '', was completed in January 2016, and cost US $400 million, placing emphasis on
improving fan experience with five expanded and redesigned fan entrances (called`` injectors''), as well as wider and more comfortable seating with more
restrooms and concession stands. After the renovations were completed, the track's grandstands include 101,000 permanent seats with the ability to increase
permanent seating to 125,000. The project was finished before the start of Speedweeks in 2016.
</item 49>

<item 50>
Elmer George
Elmer George was married to Mari Hulman George, daughter of Tony Hulman, owner of the Indianapolis Motor Speedway. Elmer and Mari had three daughters and one
son, Tony George, founder of the Indy Racing League, and Ex-CEO of the Indianapolis Motor Speedway. Elmer had two children from a previous marriage, Joseph F.
George and Carolyn Coffey.
</item 50>
=== END ITEM id=acdd58d6afd43f85 ===

=== ITEM id=852ba999f8a10b95 ===
Gold sentences and facts:
Sentence 0: Warner Bros. Records Parent company Warner Music Group Founded March 19, 1958; 60 years ago (1958 - 03 - 19) Founder James Conkling Distributor (s) Self - distributed (In the US) WEA International (Outside the US) Rhino Entertainment Company (Re-issues) Genre Various Country of origin United States Location Burbank, California, U.S. Official website warnerbrosrecords.com
  Fact 0.0: Warner Bros. Records has the parent company Warner Music Group.
  Fact 0.1: Warner Bros. Records was founded March 19, 1958.
  Fact 0.2: Warner Bros. Records was founded 60 years ago (1958-03-19).
  Fact 0.3: Warner Bros. Records was founded by James Conkling.
  Fact 0.4: In the US, Warner Bros. Records is self-distributed.
  Fact 0.5: Outside the US, Warner Bros. Records is distributed by WEA International.
  Fact 0.6: Rhino Entertainment Company distributes Warner Bros. Records re-issues.
  Fact 0.7: The genre of Warner Bros. Records is various.
  Fact 0.8: The country of origin of Warner Bros. Records is the United States.
  Fact 0.9: Warner Bros. Records is located in Burbank, California, U.S.
  Fact 0.10: The official website of Warner Bros. Records is warnerbrosrecords.com.
Sentence 1: Nicolette by Nicolette Larson was released by Warner Bros. Records in 1978. It reached #15 on the US pop charts and #1 in Canada and was certified Gold in both markets.
  Fact 1.0: Nicolette by Nicolette Larson was released by Warner Bros. Records in 1978.
  Fact 1.1: Nicolette reached #15 on the US pop charts.
  Fact 1.2: Nicolette reached #1 in Canada.
  Fact 1.3: Nicolette was certified Gold in the US and in Canada.
Sentence 2: Neil Young recorded the song for his 1978 album Comes a Time, with harmony vocals from Nicolette Larson, and on The Band's The Last Waltz. It has received significant airplay over album oriented rock and classic rock radio stations and has become part of Young's concert repertoire, including featured performances during Young's yearly appearances at Farm Aid benefit concerts.
  Fact 2.0: Neil Young recorded the song for his 1978 album Comes a Time.
  Fact 2.1: Nicolette Larson provided harmony vocals on Neil Young's recording of the song for Comes a Time.
  Fact 2.2: Neil Young recorded the song on The Band's The Last Waltz.
  Fact 2.3: The song has received significant airplay over album oriented rock radio stations.
  Fact 2.4: The song has received significant airplay over classic rock radio stations.
  Fact 2.5: The song has become part of Neil Young's concert repertoire.
  Fact 2.6: The song has had featured performances during Young's yearly appearances at Farm Aid benefit concerts.

Retrieved items:
<item 1>
Sony Music
In 1986, CBS sold its music publishing arm, CBS Songs, to Stephen Swid, Martin Bandier, and Charles Koppelman for $125 million making it the foundation of their
SBK Entertainment.
</item 1>

<item 2>
Nothing Records
Nothing Records was an American record label specializing in industrial rock and electronic music, founded by John Malm Jr. and Trent Reznor in 1992. It is
considered an example of a vanity label, where an artist is able to run a label with some degree of independence from within a larger parent company, in this
case being Interscope Records.
</item 2>

<item 3>
Warner Records
Warner Bros. Records Parent company Warner Music Group Founded March 19, 1958; 60 years ago (1958 - 03 - 19) Founder James Conkling Distributor (s) Self -
distributed (In the US) WEA International (Outside the US) Rhino Entertainment Company (Re-issues) Genre Various Country of origin United States Location
Burbank, California, U.S. Official website warnerbrosrecords.com
</item 3>

<item 4>
Ohio (Crosby, Stills, Nash & Young song)
``Ohio ''is a protest song and counterculture anthem written and composed by Neil Young in reaction to the Kent State shootings of May 4, 1970, and performed by
Crosby, Stills, Nash & Young. It was released as a single, backed with Stephen Stills's`` Find the Cost of Freedom'', peaking at number 14 on the US Billboard
Hot 100 and number 16 in Canada. Although a live version of ``Ohio ''was included on the group's 1971 double album Four Way Street, the studio versions of both
songs did not appear on an LP until the group's compilation So Far was released in 1974. The song also appeared on the Neil Young compilation albums Decade,
released in 1977, and Greatest Hits, released in 2004.
</item 4>

<item 5>
Apple Records
Apple Records is a record label founded by the Beatles in 1968 as a division of Apple Corps Ltd. It was initially intended as a creative outlet for the Beatles,
both as a group and individually, plus a selection of other artists including Mary Hopkin, James Taylor, Badfinger, and Billy Preston. In practice, the roster
had become dominated by the mid-1970s with releases of the former Beatles as solo artists. Allen Klein managed the label from 1969 to 1973, then it was managed
by Neil Aspinall on behalf of the Beatles and their heirs. Aspinall retired in 2007 and was replaced by Jeff Jones.
</item 5>

<item 6>
Voices of Wonder
Voices of Wonder aka Voice of Wonder Records was one of the most important rock record labels in Oslo, Norway in the early 1990s. The label was fronted by a
small and intimate record store on Olaf Ryes plass, which in addition to the labels own artists specialized in the English Earache Records and the American Sub
Pop labels.
</item 6>

<item 7>
Crazy Horse (band)
Crazy Horse is an American rock band best known for their association with Neil Young. Beginning in 1969 and continuing to the present day, they have been
co-credited on a number of Young's albums, with 11 studio albums and numerous live albums being billed as by Neil Young and Crazy Horse. They have also released
six studio albums of their own, issued between 1971 and 2009.
</item 7>

<item 8>
Four Strong Winds
Neil Young recorded the song for his 1978 album Comes a Time, with harmony vocals from Nicolette Larson, and on The Band's The Last Waltz. It has received
significant airplay over album oriented rock and classic rock radio stations and has become part of Young's concert repertoire, including featured performances
during Young's yearly appearances at Farm Aid benefit concerts.
</item 8>

<item 9>
Old Ways
Old Ways is the 14th studio album by Canadian musician and singer-songwriter Neil Young, released on August 12, 1985 on Geffen Records.
</item 9>

<item 10>
Sony Music
RCA/Jive Label Group CEO Barry Weiss left the company in March 2011 to become the new CEO of Island Def Jam and Universal Republic, which were both part of
Universal Music Group. Weiss had been the RCA/Jive Label Group CEO since 2008 and was head of Jive Records since 1991.
</item 10>
=== END ITEM id=852ba999f8a10b95 ===

=== ITEM id=0fced8a5ebdd9a75 ===
Gold sentences and facts:
Sentence 0: Till dom ensamma is a song written by Mauro Scocco, and recorded by himself on the 1991 album Dr. Space dagbok, and released as a single the same year.
  Fact 0.0: Till dom ensamma is a song written by Mauro Scocco.
  Fact 0.1: Till dom ensamma was recorded by Mauro Scocco himself on the 1991 album Dr. Space dagbok.
  Fact 0.2: Till dom ensamma was released as a single in 1991.
Sentence 1: Mauro Scocco (born 11 September 1962) is a Swedish pop artist of Italian descent. He has been described as "one of the sharpest songwriters in Sweden". Scocco was the singer for the pop group Ratata (1980–83) transformed into a duo with Johan Ekelund (1983–89). After Ratata, Scocco has continued as a solo artist since. In 2014, he cooperated with Plura Jonsson releasing a joint album as "Mauro & Plura".
  Fact 1.0: Mauro Scocco was born on 11 September 1962.
  Fact 1.1: Mauro Scocco is a Swedish pop artist of Italian descent.
  Fact 1.2: Mauro Scocco has been described as 'one of the sharpest songwriters in Sweden'.
  Fact 1.3: Mauro Scocco was the singer for the pop group Ratata (1980–83).
  Fact 1.4: Ratata was transformed into a duo with Johan Ekelund (1983–89).
  Fact 1.5: Mauro Scocco has continued as a solo artist since Ratata.
  Fact 1.6: In 2014, Mauro Scocco cooperated with Plura Jonsson, releasing a joint album as 'Mauro & Plura'.

Retrieved items:
<item 1>
Slavko Šurdonja
Slavko Šurdonja (1 October 1912 in Sušak – 8 January 1943 in Belgrade) was a Croatian, Yugoslav international, football player.
</item 1>

<item 2>
Antonio Squarcialupi
Antonio Squarcialupi (27 March 1416 – 6 July 1480) was an Italian organist and composer. He was the most famous organist in Italy in the mid-15th century.
</item 2>

<item 3>
Gianluca Bollini
Gianluca Bollini is a Sammarinese footballer who plays for Sporting NovaValmarecchia and the San Marino national football team. He was born March 24, 1980.
</item 3>

<item 4>
Mauro Scocco
Mauro Scocco (born 11 September 1962) is a Swedish pop artist of Italian descent. He has been described as "one of the sharpest songwriters in Sweden". Scocco
was the singer for the pop group Ratata (1980–83) transformed into a duo with Johan Ekelund (1983–89). After Ratata, Scocco has continued as a solo artist
since. In 2014, he cooperated with Plura Jonsson releasing a joint album as "Mauro & Plura".
</item 4>

<item 5>
Armando Segato
Armando Segato (; 3 May 1930 – 19 February 1973) was an Italian footballer and manager who played as a midfielder.
</item 5>

<item 6>
Sarah (Mauro Scocco song)
"Sarah" is a song written and recorded by Mauro Scocco on the 1988 album "Mauro Scocco". The song charted at Svensktoppen for 14 veckor weeks between 7 October
1988-22 January 1989, topping the chart. The single was released in 1988, and topped the Swedish singles chart. Sarah also became the most popular Trackslistan
song of 1988.
</item 6>

<item 7>
Långa nätter
Långa nätter is the debut album by singer-songwriter Melissa Horn, released April 30, 2008, on Sony Music Entertainment. It was produced by Lasse Englund and
Jan Radesjö. The album features the singles "Långa nätter", "En famn för mig" and "Som jag hade dig förut", a duet with Lars Winnerbäck.
</item 7>

<item 8>
Egidio Calloni
Egidio Calloni (born 1 December 1952 in Busto Arsizio, Province of Varese) is an Italian former football striker, best known for his stint at A.C. Milan.
</item 8>

<item 9>
Till dom ensamma
Till dom ensamma is a song written by Mauro Scocco, and recorded by himself on the 1991 album Dr. Space dagbok, and released as a single the same year.
</item 9>

<item 10>
Giovanni Sgro
Born in Seminara, Italy, Sgro emigrated to Australia in 1952. He was a painter and decorator. He was founding President of FILEF (Federation of Italian Migrant
</item 10>
=== END ITEM id=0fced8a5ebdd9a75 ===
