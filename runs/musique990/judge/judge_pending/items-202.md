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

=== ITEM id=53035414feb271d8 ===
Gold sentences and facts:
Sentence 0: The Messenger is a 2002 Novel by Markus Zusak, and winner of the 2003 Children's Book Council of Australia Book of the Year Award.
  Fact 0.0: The Messenger is a 2002 novel.
  Fact 0.1: The Messenger was written by Markus Zusak.
  Fact 0.2: The Messenger won the 2003 Children's Book Council of Australia Book of the Year Award.
Sentence 1: The Book Thief is a 2013 World War II war drama film directed by Brian Percival and starring Geoffrey Rush, Emily Watson, and Sophie Nélisse. The film is based on the 2005 novel The Book Thief by Markus Zusak and adapted by Michael Petroni. The film is about a young girl living with her adoptive German family during the Nazi era. Taught to read by her kind - hearted foster father, the girl begins ``borrowing ''books and sharing them with the Jewish refugee being sheltered by her foster parents in their home. The film features a musical score by Oscar - winning composer John Williams.
  Fact 1.0: The Book Thief is a 2013 World War II war drama film.
  Fact 1.1: The Book Thief film was directed by Brian Percival.
  Fact 1.2: The Book Thief film stars Geoffrey Rush, Emily Watson, and Sophie Nélisse.
  Fact 1.3: The Book Thief film is based on the 2005 novel The Book Thief.
  Fact 1.4: The 2005 novel The Book Thief was written by Markus Zusak.
  Fact 1.5: The Book Thief film was adapted by Michael Petroni.
  Fact 1.6: The Book Thief film is about a young girl living with her adoptive German family during the Nazi era.
  Fact 1.7: The girl is taught to read by her kind-hearted foster father.
  Fact 1.8: The girl begins borrowing books and sharing them with the Jewish refugee sheltered by her foster parents in their home.
  Fact 1.9: The Book Thief film features a musical score by Oscar-winning composer John Williams.
Sentence 2: Thirty nations sent competitors, which was the highest number of participants at a Winter Games. New Zealand and Portugal took part in the Winter Olympic Games for the first time. Australia, Germany, and Japan returned after a 16-year absence. South Korea, Liechtenstein, and Turkey competed in 1948 but did not participate in the 1952 Games.
  Fact 2.0: Thirty nations sent competitors.
  Fact 2.1: The thirty nations that sent competitors was the highest number of participants at a Winter Games.
  Fact 2.2: New Zealand took part in the Winter Olympic Games for the first time.
  Fact 2.3: Portugal took part in the Winter Olympic Games for the first time.
  Fact 2.4: Australia returned after a 16-year absence.
  Fact 2.5: Germany returned after a 16-year absence.
  Fact 2.6: Japan returned after a 16-year absence.
  Fact 2.7: South Korea competed in 1948.
  Fact 2.8: Liechtenstein competed in 1948.
  Fact 2.9: Turkey competed in 1948.
  Fact 2.10: South Korea did not participate in the 1952 Games.
  Fact 2.11: Liechtenstein did not participate in the 1952 Games.
  Fact 2.12: Turkey did not participate in the 1952 Games.
Sentence 3: New Zealand Use National flag and state ensign Proportion 1: 2 Adopted 24 March 1902 In use since 1869 Design A Blue Ensign with the Southern Cross of four white - edged red five - pointed stars centered on the outer half of the flag.
  Fact 3.0: New Zealand's national flag and state ensign has a proportion of 1:2.
  Fact 3.1: New Zealand's national flag and state ensign was adopted on 24 March 1902.
  Fact 3.2: New Zealand's national flag and state ensign has been in use since 1869.
  Fact 3.3: New Zealand's national flag design is a Blue Ensign.
  Fact 3.4: The New Zealand flag has the Southern Cross on it.
  Fact 3.5: The Southern Cross on the New Zealand flag consists of four white-edged red five-pointed stars.
  Fact 3.6: The stars on the New Zealand flag are centered on the outer half of the flag.

Retrieved items:
<item 1>
Golden Fleece
In Greek mythology, the Golden Fleece (Greek: χρυσόμαλλον δέρας chrysómallon déras) is the fleece of the gold - haired winged ram, which was held in Colchis.
The fleece is a symbol of authority and kingship. It figures in the tale of the hero Jason and his crew of Argonauts, who set out on a quest for the fleece by
order of King Pelias, in order to place Jason rightfully on the throne of Iolcus in Thessaly. Through the help of Medea, they acquire the Golden Fleece. The
story is of great antiquity and was current in the time of Homer (eighth century BC). It survives in various forms, among which the details vary.
</item 1>

<item 2>
Olympic Games ceremony
Each country's delegation is led by a sign with the name of their country and by their nation's flag. Traditionally, Greece always enters first and leads the
parade because of its historical status as the progenitor of the Olympics, and the host nation enters last. All other participating teams enter after Greece and
before the host nation, in order according to a language selected by the organizing committee for those games, which is usually the dominant language in the
area of the host city. Announcers announce each country's name in English, French and the dominant language of the area of the host city, if neither English nor
French is the dominant language.
</item 2>

<item 3>
Winning Colors (novel)
Winning Colors is the third novel in the space opera, military science fiction Familias Regnant fictional universe written by Elizabeth Moon; it continues the
plot centered on the adventures of captain Heris Serrano and the maturation of several wealthy Families' scions, which was begun in "Hunting Party" and
continued in "Sporting Chance".
</item 3>

<item 4>
The Night in Lisbon
The Night in Lisbon () is a novel by Erich Maria Remarque published in 1962. It revolves around the plight of two German refugees in the opening months of World
War II. One of the refugees relates their story during the course of a single night in Lisbon in 1942. The story he recounts is mainly a romantic one, and also
contains a lot of action with arrests, escapes and near-misses. The novel is realistic, Remarque was himself a German refugee (although the novel is fictional
and only loosely based on the experience of Remarque's friend, novelist Hans Habe), and provides insight into refugee life in Europe during the early days of
the war. The book completed what was known as Remarque’s "emigre trilogy" along with "Flotsam" and "Arch of Triumph". It was Remarque's last completed work.
</item 4>

<item 5>
Signing of the United States Declaration of Independence
The signing of the United States Declaration of Independence occurred primarily on August 2, 1776 at the Pennsylvania State House, Independence Hall in
Philadelphia, Pennsylvania. The 56 delegates to the Second Continental Congress represented the 13 former colonies which had declared themselves the ``United
States of America, ''and they endorsed the Declaration of Independence which the Congress had approved on July 4, 1776. The Declaration proclaimed that the
former Thirteen Colonies then at war with Great Britain were now a sovereign, independent nation and thus no longer a part of the British Empire. The signers'
names are grouped by state, with the exception of President of the Continental Congress John Hancock; the states are arranged geographically from north to
south.
</item 5>

<item 6>
United States men's national basketball team
United States 2019 FIBA World Cup FIBA ranking 1 (28 February 2018) Joined FIBA 1934 FIBA zone FIBA Americas National federation USA Basketball Coach Jeff Van
Gundy: FIBA AmeriCup FIBA World Cup Qualifiers Gregg Popovich: FIBA World Cup Olympic Games Nickname (s) Team USA Olympic Games Appearances 18 Medals Gold:
(1936, 1948, 1952, 1956, 1960, 1964, 1968, 1976, 1984, 1992, 1996, 2000, 2008, 2012, 2016) Silver: (1972) Bronze: (1988, 2004) FIBA World Cup Appearances 17
Medals Gold: (1954, 1986, 1994, 2010, 2014) Silver: (1950, 1959, 1982) Bronze: (1974, 1990, 1998,
</item 6>

<item 7>
Zimbabwe at the Olympics
Zimbabwe participated for the first time at the Olympic Games under its current name in 1980, and has sent athletes to compete in every Summer Olympic Games
since then. Previously, it competed at the Games under the name Rhodesia in 1928, 1960 and 1964. The 2014 Winter Olympics in Sochi marked Zimbabwe's first
participation at the Winter Olympic Games, with Oskar Hauser, the Austrian born Zimbabwean, participating in the biathlon.
</item 7>

<item 8>
Fair Antigua, We Salute Thee
``Fair Antigua, We Salute Thee ''is the national anthem of Antigua and Barbuda. Written by Novelle Hamilton Richards and composed by Walter Garnet Picart
Chambers, it was adopted as the anthem in 1967 while Antigua and Barbuda were still a British colony. It was adopted as the national anthem upon independence in
1981.`` God Save the Queen'' is still the royal anthem.
</item 8>

<item 9>
List of countries and territories with the Union Jack displayed on their flag
This is a list of countries and territories with a flag that incorporates the Union Jack. Six Commonwealth nations have the Union Jack on their national flag.
The first Commonwealth country to drop the Union Jack was Canada in 1965, after adopting a new national flag. The most recent country to drop the Union Jack
from its flag was South Africa in 1994, after adopting a new national flag. The only overseas territory without the Union Jack on its current flag is Gibraltar.
</item 9>

<item 10>
Red
After the Communist Party of China took power in 1949, the flag of China became a red flag with a large star symbolizing the Communist Party, and smaller stars
symbolizing workers, peasants, the urban middle class and rural middle class. The flag of the Communist Party of China became a red banner with a hammer and
sickle, similar to that on the Soviet flag. In the 1950s and 1960s, other Communist regimes such as Vietnam and Laos also adopted red flags. Some Communist
countries, such as Cuba, chose to keep their old flags; and other countries used red flags which had nothing to do with Communism or socialism; the red flag of
Nepal, for instance, represents the national flower.
</item 10>

<item 11>
Tour de France records and statistics
Country # France 702 Belgium 471 Italy 268 Netherlands 171 Spain 127 Germany 87 Luxembourg 70 United Kingdom 67 Country # Switzerland 60 Australia 30 Denmark 18
United States 18 Norway 17 Colombia 16 Portugal 12 Ireland 11 Country # Russia 11 Slovakia 9 Uzbekistan 9 Kazakhstan 5 Poland 5 Austria Estonia Ukraine Country
# Czech Republic Mexico Latvia Brazil Canada South Africa Sweden Lithuania Slovenia
</item 11>

<item 12>
Philadelphia
Philadelphia is home to many national historical sites that relate to the founding of the United States. Independence National Historical Park is the center of
these historical landmarks being one of the country's 22 UNESCO World Heritage Sites. Independence Hall, where the Declaration of Independence was signed, and
the Liberty Bell are the city's most famous attractions. Other historic sites include homes for Edgar Allan Poe, Betsy Ross, and Thaddeus Kosciuszko, early
government buildings like the First and Second Banks of the United States, Fort Mifflin, and the Gloria Dei (Old Swedes') Church. Philadelphia alone has 67
National Historic Landmarks, the third most of any city in the country.
</item 12>

<item 13>
List of IIHF World Championship medalists
As of 2016, 81 tournaments have been staged. From 1920 to 1930, the Winter Olympic Games Ice Hockey Tournaments held counted as the World Championships and no
tournaments in between were held. No championships were held from 1940 to 1946 due to World War II, nor during the Olympic years 1980, 1984 and 1988. Ten
nations have won a gold medal at the World Championships and a total of fourteen have won medals. Canada has won 48 medals, the most of any nation. The Soviet
Union, which began competing in 1954 and last competed in 1991, captured a medal in every tournament they entered. In winning the 2006 World Championships,
Sweden became the first nation in sports history to win an Olympic gold as well as a separate World Championship in the same season.
</item 13>

<item 14>
Australia at the 2018 Commonwealth Games
Being the host nation, Australia sent a contingent of 474 athletes, participating in all of the 18 sports staged. Though only 469 competed. This was the highest
number of athletes to represent Australia in a Commonwealth Games ever, eclipsing their previous record of 417 athletes at the 2014 Glasgow Commonwealth Games.
Hockey athlete Mark Knowles was the country's flag bearer during the opening ceremony.
</item 14>

<item 15>
In Plenty and In Time of Need
``In Plenty and In Time of Need ''is the national anthem of the country of Barbados. It was written by Irving Burgie (1926 --) and was composed by C. Van Roland
Edwards (1912 -- 1985). As one part of the West Indies Federation from 1958 -- 1962, Barbados' anthem was supposed to be Forged from the Love of Liberty (which
is currently the national anthem of Trinidad and Tobago), however the current anthem was created with Barbados' moves toward full independence. This song was
then adopted by Barbados when it became independent in 1966.
</item 15>

<item 16>
Switzerland
Swiss are fans of football and the national team is nicknamed the 'Nati'. The headquarters of the sport's governing body, the International Federation of
Association Football (FIFA), is located in Zürich. Switzerland hosted the 1954 FIFA World Cup, and was the joint host, with Austria, of the Euro 2008
tournament. The Swiss Super League is the nation's professional club league. For the Brasil 2014 World Cup finals tournament, the country's German-speaking
cantons will be closely monitored by local police forces to prevent celebrations beyond one hour after matches end. Europe's highest football pitch, at 2,000
metres (6,600 ft) above sea level, is located in Switzerland and is named the Ottmar Hitzfeld Stadium.
</item 16>

<item 17>
1983 America's Cup
The 1983 America's Cup was the occasion of the first winning challenge to the New York Yacht Club, which had successfully defended the cup over a period of 132
years. An Australian syndicate representing the Royal Perth Yacht Club fielded the Australia II, skippered by John Bertrand, against defender Liberty, skippered
by Dennis Conner. Australia II won the match races to win the America's Cup, ending the longest winning streak in sporting history and ending U.S. domination of
the racing series.
</item 17>

<item 18>
Red
Surveys show that red is the color most associated with courage. In western countries red is a symbol of martyrs and sacrifice, particularly because of its
association with blood. Beginning in the Middle Ages, the Pope and Cardinals of the Roman Catholic Church wore red to symbolize the blood of Christ and the
Christian martyrs. The banner of the Christian soldiers in the First Crusade was a red cross on a white field, the St. George's Cross. According to Christian
tradition, Saint George was a Roman soldier who was a member of the guards of the Emperor Diocletian, who refused to renounce his Christian faith and was
martyred. The Saint George's Cross became the Flag of England in the 16th century, and now is part of the Union Flag of the United Kingdom, as well as the Flag
of the Republic of Georgia.
</item 18>

<item 19>
1980 Summer Olympics boycott
The 1980 Summer Olympics boycott was one part of a number of actions initiated by the United States to protest the Soviet invasion of Afghanistan. The Soviet
Union, which hosted the 1980 Summer Olympics, and other countries would later boycott the 1984 Summer Olympics in Los Angeles.
</item 19>

<item 20>
Gold reserve
Top 20 according to World Gold Council's latest rankings (as at September 2017) Rank Country / Organization Gold holdings (in tonnes) Gold's share of forex
reserves United States 8,133.5 74.6% Germany 3,374.1 69.1% International Monetary Fund 2,814.0 N / A Italy 2,451.8 67.2% 5 France 2,435.9 65.0% 6 China 1,842.6
2.4% 7 Russia 1,729.4 16.8% 8 Switzerland 1,040.0 5.5% 9 Japan 765.2 2.5% 10 Netherlands 612.5 66.0% 11 India 557.8 5.8% 12 European Central Bank 504.8 24.0% 13
Turkey 482.9 18.3% 14 Taiwan 423.6 3.7% 15 Portugal 382.5 58.6% 16 Saudi Arabia 322.9 2.6% 17 United Kingdom 310.3 7.
</item 20>

<item 21>
Yugoslavia at the Olympics
Federal Republic of Yugoslavia, formed as a joint state by only Montenegro and Serbia after the breakup of Yugoslavia, from 1992–2002 (due to UN ban allowed to
compete as Independent Olympic Participants at the 1992 Summer Olympics and was not allowed to compete at 1994 Winter Olympics)Two of the successor nations
(Croatia and Slovenia) began to compete as independent teams at the Olympics starting at the 1992 Winter Games and Bosnia and Herzegovina at the 1992 Summer
Games and as of the 2008 Summer Olympics, all six successor nations, former socialist republics, have participated independently. Kosovo, a former autonomous
province, made its Olympic debut as an independent national team at the 2016 Summer Olympics.
</item 21>

<item 22>
Frank Synott
Francis Allen "Red" Synott (December 28, 1890 in Chatham, New Brunswick – October 12, 1945 in Boston, Massachusetts) was an ice hockey star of the early 1920s,
playing on the first two United States hockey teams, and winning silver medals with them in 1920 and 1924. Besides the Olympics, he won a world championship
with the U.S. in 1920.
</item 22>

<item 23>
1994 FIFA World Cup
Brazil won the tournament after beating Italy 3 -- 2 in a penalty shootout at the Rose Bowl in Pasadena, California near Los Angeles, after the game had ended 0
-- 0 after extra time. It was the first World Cup final to be decided on penalties. The victory made Brazil the first nation to win four World Cup titles.
Greece, Nigeria and Saudi Arabia made their first appearances at the tournament, as did Russia, following the breakup of the Soviet Union. A united Germany team
took part in the tournament, as the country was reunified in 1990, a few months after West Germany's victory in the 1990 World Cup.
</item 23>

<item 24>
Germans
Since the 2006 FIFA World Cup, the internal and external evaluation of Germany's national image has changed. In the annual Nation Brands Index global survey,
Germany became significantly and repeatedly more highly ranked after the tournament. People in 20 different states assessed the country's reputation in terms of
culture, politics, exports, its people and its attractiveness to tourists, immigrants and investments. Germany has been named the world's second most valued
nation among 50 countries in 2010. Another global opinion poll, for the BBC, revealed that Germany is recognised for the most positive influence in the world in
2010. A majority of 59% have a positive view of the country, while 14% have a negative view.
</item 24>

<item 25>
Kingdom of Iceland
On 1 December 1918, the Act of Union, an agreement with Denmark, recognized Iceland as a fully sovereign state, an independent country in personal union with
Denmark through a common monarch. The Kingdom of Iceland established its own flag and coat of arms and asked that Denmark represent its foreign affairs and
defence interests on its behalf while retaining full control over its foreign affairs and defence. Iceland opened its first Embassy in 1920. The Act would be
reviewed in 1940 and could be revoked three years later if agreement to continue it could not be reached.
</item 25>

<item 26>
Isaac Ntiamoah
He was a member of the Australian 4 × 100 m relay team that equalled the Australian record when they qualified for the finals at the 2012 London Olympics. In
the final the team finished sixth. Ntiamoah also took a fourth place in the relay at the 2010 Commonwealth Games.
</item 26>

<item 27>
Joseph Crockett
Joseph "Joe" William Crockett (February 16, 1905 – July 11, 2001) was an American sport shooter who competed in the 1924 Summer Olympics.
</item 27>

<item 28>
In the Shadow of Greatness
In the Shadow of Greatness is a 2012 book written by 33 members of the United States Naval Academy Class of 2002 and published by the United States Naval
Institute. The authors describe how their lives were shaped by their experiences at the Academy, the September 11 attacks, and events following graduation.
</item 28>

<item 29>
Traitor or Patriot
Traitor or Patriot (Original French-language title: Traître ou Patriote) is a Quebec documentary produced by the National Film Board of Canada (NFB) in 2000. It
is directed by and starring Jacques Godbout. Its style belongs to the Quebec cinéma direct school of filmmaking.
</item 29>

<item 30>
National Football League team captains
Players who have been named a team captain typically have a ``C ''patch on their jerseys. There is a standard design used by all teams participating in the
captaincy program. The patches are in team colors and are worn on the front left or right breast (depending on other patches, etc. worn by the specific team).
The number of stars filled in on the patch represents the number of consecutive years that player has been named captain by that team. If they've been named
captain for longer than four years, the`` C'' on the patch is gold. Some teams (e.g. Pittsburgh and New England) do not have this patch on their jerseys but
still designate captains. In the case of the Green Bay Packers, they would use weekly captains during the regular season, but would switch to assigning captains
whenever they qualify for the playoffs.
</item 30>

<item 31>
North Korea at the Olympics
North Korea (Democratic People's Republic of Korea) first participated at the Olympic Games in 1964, appearing only in the Winter Olympic Games that year. Eight
years later in 1972, the nation first participated at the Summer Olympic Games. Since then, the nation has appeared in every Summer Games, except when North
Korea joined the Soviet - led boycott of the 1984 Summer Olympics, and when they boycotted the 1988 Games in Seoul, South Korea.
</item 31>

<item 32>
Proof of Life
The Republic of Tecala, where most of Proof of Life is set, is a fictional South American country. Tecala has long been the scene of an internal conflict
between its government forces and the Liberation Army of Tecala (ELT). The ELT was originally a Marxist guerrilla group supported by the Soviet Union, but after
the Soviet Union's dissolution in 1991, the ELT's primary source of funding fell through, and they began kidnapping people for ransom to fund their operations.
A map seen in the film is that of Ecuador. The country's capital Quito was chosen along with the eastern jungle and the nearby city of Baños de Agua Santa in
the Ecuadorian Andes.
</item 32>

<item 33>
Flag of New Zealand
New Zealand Use National flag and state ensign Proportion 1: 2 Adopted 24 March 1902 In use since 1869 Design A Blue Ensign with the Southern Cross of four
white - edged red five - pointed stars centered on the outer half of the flag.
</item 33>

<item 34>
Albania at the Olympics
Albania first participated at the Summer Olympic Games in 1972. They missed the next four games, two of them due to the 1980 and 1984 boycotts, but returned for
the 1992 games in Barcelona. They have appeared in all games since then. They made their Winter Olympic Games debut in 2006. Albania normally competes in events
that include swimming, athletics, weightlifting, shooting and wrestling. The country has not yet won an Olympic medal, and along with Bosnia and Herzegovina, it
is the only European non-microstate without an Olympic medal. They have been represented by the Albanian National Olympic Committee since 1972.
</item 34>

<item 35>
Anton Julen
Anton Julen (20 February 1898 – August 1982) was a cross country skier from Zermatt, Switzerland who competed in military patrol at the first winter Olympics in
Chamonix in 1924. The Swiss team, which consisted of Alfred Aufdenblatten, Alfons Julen, Anton Julen and Denis Vaucher, finished first in the competition. He
was brother of Alfons Julen, and cousin of the Olympians Oswald Julen (Nordic combined) and Simon Julen (cross country skiing).
</item 35>

<item 36>
President of the International Olympic Committee
President of the International Olympic Committee Président du Comité international olympique Olympic rings Incumbent Thomas Bach since 10 September 2013
International Olympic Committee Style His Excellency Member of IOC Executive Board Residence Lausanne Palace Seat IOC Headquarters, Lausanne, Switzerland
Appointer IOC Session Elected by the IOC Members by secret ballot Term length Eight years Renewable once for four years Constituting instrument Olympic Charter
Formation 1894 First holder Demetrius Vikelas Website International Olympic Committee
</item 36>

<item 37>
Somalis
The Somali flag is an ethnic flag conceived to represent ethnic Somalis. It was created in 1954 by the Somali scholar Mohammed Awale Liban, after he had been
selected by the labour trade union of the Trust Territory of Somalia to come up with a design. Upon independence in 1960, the flag was adopted as the national
flag of the nascent Somali Republic. The five-pointed Star of Unity in the flag's center represents the Somali ethnic group inhabiting the five territories in
Greater Somalia.
</item 37>

<item 38>
1952 Winter Olympics
Thirty nations sent competitors, which was the highest number of participants at a Winter Games. New Zealand and Portugal took part in the Winter Olympic Games
for the first time. Australia, Germany, and Japan returned after a 16-year absence. South Korea, Liechtenstein, and Turkey competed in 1948 but did not
participate in the 1952 Games.
</item 38>

<item 39>
Australian five-dollar note
On the 1995 design, Queen Elizabeth II is on the obverse, along with eucalyptus leaves. There is a number 5 in the right hand corner of both sides. The word
``Australia ''is written to the left of the Queen. Parliament house appears on the reverse. On the 2001 commemorative design, Sir Henry Parkes appears on the
obverse and Catherine Helen Spence on the reverse.
</item 39>

<item 40>
National Antarctic Program
Till date 48 countries have signed the Antarctic Treaty which was drafted and negotiated back in 1959. Out of these, only 28 countries have the Consultative
status i.e. these Parties have the right to participate in Antarctic Treaty Consultative Meetings (ATCM) and are accordingly known as Consultative Parties and
their presence in Antarctica is shown by carrying substantial research there.
</item 40>

<item 41>
Hymn to Liberty
The ``Hymn to Liberty ''or`` Hymn to Freedom'' (Greek: Ύμνος εις την Ελευθερίαν, Ýmnos is tin Eleftherían pronounced (ˈimnos is tin elefθeˈrian), also Greek:
Υμνος προς την Ελευθερίαν Ýmnos pros tin Eleftherían pronounced (ˈim. nos pros tin elefθe'ri.an)) is a poem written by Dionysios Solomos in 1823 that consists
of 158 stanzas, which is used as the national anthem of Greece and Cyprus. It was set to music by Nikolaos Mantzaros, and is the longest national anthem in the
world by length of text. In 1865, the first three stanzas (and later the first two) officially became the national anthem of Greece and, from 1966, also that of
the Republic of Cyprus.
</item 41>

<item 42>
Jamaica at the 1980 Summer Olympics
Jamaica competed at the 1980 Summer Olympics in Moscow, USSR. 18 competitors, 11 men and 7 women, took part in 15 events in 2 sports. The Russian alphabet and
Japan's participation in the American-led boycott of the games placed it last before the host nation in the Parade of Nations.
</item 42>

<item 43>
This Ain't No Rag, It's a Flag
"This Ain't No Rag, It's a Flag", is a song written and performed by the Charlie Daniels Band and released as a bonus track on their 2001 album "Live!". It was
released in November 2001 as the first and only single from the live album. This song was written in response to the September 11 attacks. Its peak position was
number 33 on the US Country charts. The song is his highest-charted single since 1989's "Simple Man".
</item 43>

<item 44>
1958 Asian Games
A record total of 1,820 athletes representing 20 member nations of the Asian Games Federation participated in the Games. The number of participating countries
was also greatest in comparison to the first two editions of the Games.
</item 44>

<item 45>
1972 Federation Cup (tennis)
The 1972 Federation Cup was the tenth edition of the most important competition between national teams in women's tennis. 31 nations participated in the
tournament, which was held at Ellis Park in Johannesburg, South Africa from 20–25 March. South Africa defeated Great Britain in the final, in what was the first
final not featuring United States or Australia, giving South Africa their first title. South Africa became the first team other than United States or Australia
to win the Fed Cup.
</item 45>

<item 46>
Somalia at the 2008 Summer Olympics
Somalia sent a delegation to compete at the 2008 Summer Olympics in Beijing, China. The country's participation at Beijing marked its seventh in the Summer
Olympics since its debut in 1972 Games. The delegation included two track and field athletes: sprinter Samiya Yuusf Omar and long-distance runner Abdinasir Said
Ibrahim. Neither athlete progressed past the first round of their respective competitions. Omar's story, having trained in Mogadishu during the Somali Civil
War, was covered by the media at the time, and later featured in a graphic novel following her death.
</item 46>

<item 47>
The Stars and Stripes Forever
In his autobiography, Marching Along, Sousa wrote that he composed the march on Christmas Day, 1896. He was on an ocean liner on his way home from a vacation
with his wife in Europe and had just learned of the recent death of David Blakely, the manager of the Sousa Band. He composed the march in his head and
committed the notes to paper on arrival in the United States. It was first performed at Willow Grove Park, just outside Philadelphia, on May 14, 1897, and was
immediately greeted with enthusiasm. Following an Act of Congress in 1987, it was officially adopted as the national march of the United States of America.
</item 47>

<item 48>
Union Jack
The origins of the earlier flag of Great Britain date back to 1606. James VI of Scotland had inherited the English and Irish thrones in 1603 as James I, thereby
uniting the crowns of England, Scotland, and Ireland in a personal union, although the three kingdoms remained separate states. On 12 April 1606, a new flag to
represent this regal union between England and Scotland was specified in a royal decree, according to which the flag of England (a red cross on a white
background, known as St George's Cross), and the flag of Scotland (a white saltire on a blue background, known as the Saltire or St Andrew's Cross), would be
joined together, forming the flag of England and Scotland for maritime purposes. King James also began to refer to a ``Kingdom of Great Britaine '', although
the union remained a personal one.
</item 48>

<item 49>
Norfolk Island
Territory of Norfolk Island Teratri a 'Norf'k Ailen (Norfuk) Flag Coat of arms Motto: ``Inasmuch ''Anthem:`` God Save the Queen'' (official) ``Come ye Blessed
''Status External Territory Capital Kingston 29 ° 02 ′ S 167 ° 57 ′ E ﻿ / ﻿ 29.03 ° S 167.95 ° E ﻿ / - 29.03; 167.95 Largest city Burnt Pine Official languages
English Norfuk Demonym Norfolk Islander Sovereign state Australia Government part of Australia Monarch Elizabeth II Administrator Eric Hutchinson Establishment
Separation from Colony of Tasmania 1 November 1856 Transfer of Territory from UK to Australia 1 July 1914 Area Total 34.6 km (13.4 sq mi) Water (%) negligible
Population 2016 census census 1,748 Density 61.9 / km (160.3 / sq mi) HDI (2008) 0.958 very high Currency Australian dollar (AUD) Time zone NFT (Norfolk Island
Time) (UTC + 11: 00) Drives on the left Calling code 672 ISO 3166 code NF Internet TLD.
</item 49>

<item 50>
The North Star (anti-slavery newspaper)
The North Star was a nineteenth - century anti-slavery newspaper published from the Talman Building in Rochester, New York by abolitionist Frederick Douglass.
The paper commenced publication on December 3, 1847 and ceased as The North Star in June 1851 when it merged with Gerrit Smith's Liberty Party Paper (based in
Syracuse, New York) to form Frederick Douglass' Paper. The North Star's slogan was ``Right is of no Sex -- Truth is of no Color -- God is the Father of us all,
and we are all Brethren. ''
</item 50>

<item 51>
Green
Many flags of the Islamic world are green, as the color is considered sacred in Islam (see below). The flag of Hamas, as well as the flag of Iran, is green,
symbolizing their Islamist ideology. The 1977 flag of Libya consisted of a simple green field with no other characteristics. It was the only national flag in
the world with just one color and no design, insignia, or other details. Some countries used green in their flags to represent their country's lush vegetation,
as in the flag of Jamaica, and hope in the future, as in the flags of Portugal and Nigeria. The green cedar of Lebanon tree on the Flag of Lebanon officially
represents steadiness and tolerance.
</item 51>

<item 52>
Athletics at the 1908 Summer Olympics – Men's 3 miles team race
The men's 3 miles team race was a unique event featured only at the 1908 Summer Olympics in London. In the team race, each competing nation sent five athletes.
For each heat, the top three athletes from each nation had their placings counted as part of the team score, though good performances by the other two could
also help the team by worsening the scores of other teams. Team scores were arrived at by adding the rankings of the top three runners from the team, with low
scores being desirable. Thus, a team that took the first three places in a heat would receive 1+2+3=6 points, the best possible score.
</item 52>

<item 53>
Pledge of Allegiance
In 1923, the National Flag Conference called for the words ``my Flag ''to be changed to`` the Flag of the United States,'' so that new immigrants would not
confuse loyalties between their birth countries and the US. The words ``of America ''were added a year later. Congress officially recognized the Pledge for the
first time, in the following form, on June 22, 1942:
</item 53>

<item 54>
Estonia
In 1989, during the "Singing Revolution", in a landmark demonstration for more independence, more than two million people formed a human chain stretching
through Lithuania, Latvia and Estonia, called the Baltic Way. All three nations had similar experiences of occupation and similar aspirations for regaining
independence. The Estonian Sovereignty Declaration was issued on 16 November 1988. On 20 August 1991, Estonia declared formal independence during the Soviet
military coup attempt in Moscow, reconstituting the pre-1940 state. The Soviet Union recognised the independence of Estonia on 6 September 1991. The first
country to diplomatically recognise Estonia's reclaimed independence was Iceland. The last units of the Russian army left on 31 August 1994.
</item 54>

<item 55>
The Patriot (2000 film)
The film was shot entirely on location in South Carolina, including Charleston, Rock Hill -- for many of the battle scenes, and Lowrys -- for the farm of
Benjamin Martin, as well as nearby Fort Lawn. Other scenes were filmed at Mansfield Plantation, an antebellum rice plantation in Georgetown, Middleton Place in
Charleston, South Carolina, at the Cistern Yard on the campus of College of Charleston, and Hightower Hall and Homestead House at Brattonsville, South Carolina,
along with the grounds of the Brattonsville Plantation in McConnells, South Carolina. Producer Mark Gordon said the production team ``tried their best to be as
authentic as possible ''because`` the backdrop was serious history,'' giving attention to details in period dress. Producer Dean Devlin and the film's costume
designers examined actual Revolutionary War uniforms at the Smithsonian Institution prior to shooting.
</item 55>

<item 56>
Tintin and the Golden Fleece
Tintin and the Golden Fleece (in the original French, "Tintin et le Mystère de La Toison d'or", meaning "Tintin and the Mystery of the Golden Fleece") is a film
first released in France on 6 December 1961. Featuring characters from "The Adventures of Tintin" comic book series written and drawn by the Belgian
writer-artist Hergé, it was a live-action film with actors made-up to look like the characters and featured an original storyline not based on any of the books.
</item 56>

<item 57>
List of U.S. states by the number of billionaires
Rank State / Region Number of billionaires California 124 New York 93 Florida 44 5 Illinois 17 Texas 48 5 Connecticut 17 7 Washington 13 11 Pennsylvania 10 15
Wisconsin 9 13 Arizona 9 25 Virginia 5 23 Minnesota 5 9 Colorado 10 10 Massachusetts 10 29 North Carolina 16 Wyoming 9 33 Hawaii 51 Washington, D.C. 8 Michigan
11 12 Tennessee 10 19 New Jersey 8 14 Georgia (U.S. state) 9 24 Oklahoma 5 45 Alaska 0 38 New Hampshire 21 Ohio 6 32 Oregon 22 Arkansas 5 17 Maryland 8 42 Utah
26 Indiana 31 Nebraska 50 Vermont 0 27 Montana 30 Kansas 39 Rhode Island 34 Iowa 40 South Carolina 35 Kentucky 20 Missouri 6 36 Louisiana 43 West Virginia 49
North Dakota 0 28 Idaho 18 Nevada 8 37 Maine 41 South Dakota 47 Mississippi 0 48 New Mexico 0 44 Alabama 0 46 Delaware 0 -- Total United States 525
</item 57>

<item 58>
America (My Country, 'Tis of Thee)
``My Country, 'Tis of Thee '', also known as`` America'', is an American patriotic song, whose lyrics were written by Samuel Francis Smith. The melody used is
the same as that of the national anthem of the United Kingdom, ``God Save the Queen '', arranged by Thomas Arne. The song served as one of the de facto national
anthems of the United States (along with songs like`` Hail, Columbia'') before the adoption of ``The Star - Spangled Banner ''as the official U.S. national
anthem in 1931.
</item 58>

<item 59>
Ice hockey at the 2018 Winter Olympics – Women's tournament
2018 Winter Olympics Tournament details Host country South Korea Dates 10 -- 22 February Teams 8 Venue (s) 2 (in 1 host city) Final positions Champions United
States (2nd title) Runner - up Canada Third place Finland Fourth place Olympic Athletes from Russia Tournament statistics Matches played 22 Goals scored 109
(4.95 per match) Attendance 85,565 (3,889 per match) Scoring leader (s) Alina Müller (10 points) MVP Mélodie Daoust ← 2014 2022 →
</item 59>

<item 60>
Olympic Channel (American TV channel)
Olympic Channel Launched July 15, 2017 (2017 - 07 - 15) (as the Olympic Channel) Owned by NBC Olympics United States Olympic Committee NBC Sports Group
(NBCUniversal) Picture format 1080i HDTV Slogan Home of Team USA Country United States Language English Broadcast area Nationwide Headquarters New York City,
New York Colorado Springs, Colorado Formerly called Bravo HD+ (2003 -- 2004) Universal HD (2004 -- 2017) Sister channel (s) NBCSN Golf Channel NBC Sports
Regional Networks Website Official website Availability Satellite DirecTV Channel 624 Dish Network Channel 389 Cable Xfinity Channel 1419 Altice USA Channel 225
Available on some cable systems Channel slots vary on each provider IPTV AT&T U-verse Channel 667 (SD) Channel 1667 (HD) Verizon FIOS Channel 91 (SD) Channel
591 (HD) Streaming media Hulu PlayStation Vue Sling TV DirecTV Now YouTube TV Fubo TV Internet Protocol television
</item 60>

<item 61>
The Faithful Spy
The Faithful Spy is a novel by "New York Times" reporter Alex Berenson. The novel won an Edgar award for Best First novel. It was published in 2006 by Random
House and deals with the September 11th terrorist attacks.
</item 61>

<item 62>
2014 Commonwealth Games opening ceremony
The final part of the Queen's Baton Relay was run by 32 Scottish volunteers nominated for giving their time to developing the nation's youth through sport. The
baton was then passed to Sir Chris Hoy, who delivered it to President of the Commonwealth Games Federation HRH Prince Imran and the Queen. The display of the
message concealed within the baton was delayed by a difficulty in opening the device.
</item 62>

<item 63>
John Kerry
On April 22, 1971, Kerry appeared before a U.S. Senate committee hearing on proposals relating to ending the war. The day after this testimony, Kerry
participated in a demonstration with thousands of other veterans in which he and other Vietnam War veterans threw their medals and service ribbons over a fence
erected at the front steps of the United States Capitol building to dramatize their opposition to the war. Jack Smith, a Marine, read a statement explaining why
the veterans were returning their military awards to the government. For more than two hours, almost 1000 angry veterans tossed their medals, ribbons, hats,
jackets, and military papers over the fence. Each veteran gave his or her name, hometown, branch of service and a statement. Kerry threw some of his own
decorations and awards as well as some given to him by other veterans to throw. As Kerry threw his decorations over the fence, his statement was: "I'm not doing
this for any violent reasons, but for peace and justice, and to try and make this country wake up once and for all."
</item 63>

<item 64>
Lacrosse at the 1932 Summer Olympics
Lacrosse was a demonstration sport at the 1932 Summer Olympics in Los Angeles. Teams from Canada and the United States played three games, with the team from
the United States winning the series 2 games to 1. Games were played in the new Los Angeles Memorial Coliseum in front of large crowds.
</item 64>

<item 65>
The Lord of the Rings
In 1957, The Lord of the Rings was awarded the International Fantasy Award. Despite its numerous detractors, the publication of the Ace Books and Ballantine
paperbacks helped The Lord of the Rings become immensely popular in the United States in the 1960s. The book has remained so ever since, ranking as one of the
most popular works of fiction of the twentieth century, judged by both sales and reader surveys. In the 2003 ``Big Read ''survey conducted in Britain by the
BBC, The Lord of the Rings was found to be the`` Nation's best - loved book''. In similar 2004 polls both Germany and Australia also found The Lord of the Rings
to be their favourite book. In a 1999 poll of Amazon.com customers, The Lord of the Rings was judged to be their favourite ``book of the millennium ''. The Lord
of the Rings was awarded the Prometheus Hall of Fame Award in 2009.
</item 65>

<item 66>
LeBron James
Basketball (2001 -- 2003) Stats at NBA.com Stats at Basketball-Reference.com Medals (hide) Men's basketball Representing the United States Olympic Games 2008
Beijing Team 2012 London Team 2004 Athens Team FIBA World Championship 2006 Japan FIBA Americas Championship 2007 Las Vegas
</item 66>

<item 67>
American football
American football Larry Fitzgerald (in blue) catches a pass while Cortland Finnegan (in red) plays defense at the 2009 Pro Bowl. Highest governing body IFAF
Nicknames Football gridiron First played November 6, 1869 New Brunswick, New Jersey, United States (Princeton vs. Rutgers) Characteristics Contact Full -
contact Team members 11 (both teams may freely substitute players between downs) Type Team sport ball game Equipment Football (leather prolate spheroid)
Football helmet Pads (shoulder and knee) Venue Football field (rectangular: 120 yards long, 53 1 / 3 yards wide) Glossary Glossary of American football Presence
Country or region Worldwide (most prominent in North America, Europe, and Japan) Olympic No (demonstrated at the 1932 Summer Olympics) World Games Yes
(invitational sport at 2005 and 2017 Games).
</item 67>

<item 68>
2008 Summer Olympics torch relay
Thailand: The April 18 relay through Bangkok was the Olympic flame's first visit to Thailand. The relay covered just over 10 km, and included Bangkok's
Chinatown. The torch was carried past Democracy Monument, Chitralada Palace and a number of other city landmarks. M.R. Narisa Chakrabongse, Green World
Foundation (GWF) chairwoman, withdrew from the torch-running ceremony, protesting against China's actions in Tibet. Several hundred protesters were present,
along with Olympic supporters. Thai authorities threatened to arrest foreign protesters and ban them from future entry into Thailand. A coalition of Thai human
rights groups announced that it would organise a "small demonstration" during the relay, and several hundred people did indeed take part in protests, facing
Beijing supporters. Intended torchbearer Mom Rajawongse Narissara Chakrabongse boycotted the relay, to protest against China's actions in Tibet. In Bangkok,
students told the media that the Chinese Embassy provided them with transportation and gave them shirts to wear.
</item 68>

<item 69>
Georgia (U.S. state)
State of Georgia Flag Seal Nickname (s): Peach State, Empire State of the South Motto (s): Wisdom, Justice, Moderation State song (s): ``Georgia on My Mind
''Official language English Spoken languages English, Spanish (7.42%) Demonym Georgian Capital (and largest city) Atlanta Largest metro Atlanta metropolitan
area Area Ranked 24th Total 59,425 sq mi (153,909 km) Width 230 miles (370 km) Length 298 miles (480 km)% water 2.6 Latitude 30.356 -- 34.985 ° N Longitude
80.840 -- 85.605 ° W Population Ranked 8th Total 10,310,371 (2016 est.)
</item 69>

<item 70>
Courtesy of the Red, White and Blue (The Angry American)
``Courtesy of the Red, White and Blue (The Angry American) ''is a song written and recorded by American country music artist Toby Keith. The song was written in
late 2001, and was inspired by Keith's father's death in March 2001, as well as the September 11, 2001 attacks on the United States later that year. It was
released in May 2002 as the lead single from the album, Unleashed. The song topped the Billboard Hot Country Singles & Tracks chart and reached number 25 on the
Billboard Hot 100 chart becoming his biggest solo hit on that chart.
</item 70>

<item 71>
Kazakhstan at the Olympics
Kazakhstan first participated at the Olympic Games as an independent nation in 1994, and has sent athletes to compete in every Games since then. Prior to the
dissolution of the Soviet Union, Kazakh athletes competed as part of the Soviet Union at the Olympics, and were also part of the Unified Team in 1992.
</item 71>

<item 72>
The Tattooed Stranger
The Tattooed Stranger is a 1950 American crime film noir shot on location in New York City, directed by Edward Montagne, and starring John Miles, Patricia Barry
(listed as Patricia White in the credits), Walter Kinsella and Frank Tweddell. The picture was one of the first films featuring Jack Lord, who went on to star
in the television series "Hawaii Five-O". It was John Miles' final film appearance.
</item 72>

<item 73>
Pedro Ferrero
Pedro Ferrero (born 21 March 1939) is a sailor from Argentina. Ferrero represented his country at the 1972 Summer Olympics in Kiel. Ferrero took 22nd place in
the Soling with Ricardo Boneo as helmsman and Héctor Campos as fellow crew member. Ferrero second appearance was during the 1976 Summer Olympics in Kingston.
Ferrero took 20th place in the Soling as helmsman with Andrés Robinson and Jorge Rão as fellow crew members. In the 1984 Summer Olympics in Long Beach,
California, Ferrero took 13th place in the Soling as helmsman with Alberto Llorens and Carlos Sanguinetti as fellow crew members. Ferrero his final Olympic
appearance came at the 1988 Summer Olympics in Pusan, Ferrero took 9th place in the Soling with Santiago Lange as helmsman and Raúl Lena as fellow crew member.
</item 73>

<item 74>
Star of David
The flag of Israel, depicting a blue Star of David on a white background, between two horizontal blue stripes was adopted on October 28, 1948, five months after
the country's establishment. The origins of the flag's design date from the First Zionist Congress in 1897; the flag has subsequently been known as the ``flag
of Zion ''.
</item 74>

<item 75>
Flag of Vatican City
The flag of Vatican City was adopted on June 7, 1929, the year Pope Pius XI signed the Lateran Treaty with Italy, creating a new independent state governed by
the Holy See. The Vatican flag is modeled on the 1808 yellow and white flag of the earlier Papal States, to which a papal tiara and keys were later added. The
Vatican (and the Holy See) also refer to it, interchangeably, as the flag of the Holy See.
</item 75>

<item 76>
Member states of NATO
Of the 29 member countries, two are located in North America (Canada and the United States) and 27 are European countries while Turkey is in Eurasia. All
members have militaries, except for Iceland which does not have a typical army (but does, however, have a coast guard and a small unit of civilian specialists
for NATO operations). Three of NATO's members are nuclear weapons states: France, the United Kingdom, and the United States. NATO has 12 original founding
member nation states, and from 18 February 1952 to 6 May 1955, it added three more member nations, and a fourth on 30 May 1982. After the end of the Cold War,
NATO added 13 more member nations (10 former Warsaw Pact members and three former Yugoslav republics) from 12 March 1999 to 5 June 2017.
</item 76>

<item 77>
List of Ramon Magsaysay Award winners
Year Recipient Nationality or Base Country Pandurang Shastri Athavale India 2001 Oung Chanthol Cambodia 2001 Dita Indah Sari Indonesia 2002 Sandeep Pandey India
2003 Aniceto Guterres Lopes Timor - Leste Benjamin Abadiano Philippines 2005 Hye - Ran Yoon South Korea 2006 Arvind Kejriwal India 2007 Chen Guangcheng China
2007 Chung To United States in Hong Kong 2008 Ananda Galappatti Sri Lanka 2009 Ka Hsaw Wa Burma 2011 Nileema Mishra India 2012 Ambrosius Ruwindrijarto Indonesia
2014 Randy Halasan Philippines 2015 Sanjiv Chaturvedi India 2016 Thodur Madabusi Krishna India
</item 77>

<item 78>
2004 Summer Olympics
The Games saw 10,625 athletes compete, some 600 more than expected, accompanied by 5,501 team officials from 201 countries. There were 301 medal events in 28
different sports. Athens 2004 marked the first time since the 1996 Summer Olympics that all countries with a National Olympic Committee were in attendance. 2004
also marked the return of the Olympic Games to the city where they began. Having previously hosted the Olympics in 1896, Athens became one of only four cities
to have hosted the Summer Olympic Games on two separate occasions at the time (together with Paris, London and Los Angeles
</item 78>

<item 79>
2008 Summer Olympics torch relay
Xinhua and CCTV quoted relay spectators who condemned the protests, to a greater extent than most Western media, but did not quote any alternate viewpoints,
providing no coverage of support for the protests by some ordinary citizens in Western countries. It quoted athletes who expressed pride at taking part in the
relays, to a greater extent than Western media, but not those who, like Marie-José Pérec, expressed understanding and support for the protestors. The Beijing
Organising Committee for the Games mentioned the "smiling faces of the elderly, children and the artists on the streets", of cheering and supportive Londoners.
Xinhua said that protesters were "radicals" who "trampled human rights" and whose activities were condemned by "the people of the world who cordially love the
Olympic spirit".
</item 79>

<item 80>
Greece
The Greek national football team, ranking 12th in the world in 2014 (and having reached a high of 8th in the world in 2008 and 2011), were crowned European
Champions in Euro 2004 in one of the biggest upsets in the history of the sport and became one of the most successful national teams in European football, being
one of only nine national teams to have won the UEFA European Championship. The Greek Super League is the highest professional football league in the country
comprising eighteen teams. The most successful are Olympiacos, Panathinaikos, AEK Athens and PAOK.
</item 80>

<item 81>
United States Declaration of Independence
The Declaration was passed on July 2 with no opposing votes. A committee of five had drafted it to be ready when Congress voted on independence. John Adams, a
leader in pushing for independence, had persuaded the committee to select Thomas Jefferson to compose the original draft of the document, which Congress edited
to produce the final version. The Declaration was a formal explanation of why Congress had voted on July 2 to declare independence from Great Britain, more than
a year after the outbreak of the American Revolutionary War. Adams wrote to his wife Abigail, ``The Second Day of July 1776, will be the most memorable Epocha,
in the History of America ''-- although Independence Day is actually celebrated on July 4, the date that the wording of the Declaration of Independence was
approved.
</item 81>

<item 82>
The Silver Sword
The Silver Sword is a novel by Ian Serraillier, a children's classic, first published in the UK in 1956 by Jonathan Cape and then by Puffin Books in 1960. It
had also been published in the US under the title Escape From Warsaw. The story is based upon fact, although fictional names are given to a few of the places
mentioned. The account of the Red Army on the march is derived from eye-witness accounts in Jan Stransky's "East Wind over Prague". "The Silver Sword" has been
adapted for television and radio.
</item 82>

<item 83>
Estonia
Sport plays an important role in Estonian culture. After declaring independence from Russia in 1918, Estonia first competed as a nation at the 1920 Summer
Olympics, although the National Olympic Committee was established in 1923. Estonian athletes took part of the Olympic Games until the country was annexed by the
Soviet Union in 1940. The 1980 Summer Olympics Sailing regatta was held in the capital city Tallinn. After regaining independence in 1991, Estonia has
participated in all Olympics. Estonia has won most of its medals in athletics, weightlifting, wrestling and cross-country skiing. Estonia has had very good
success at the Olympic games given the country's small population. Estonia's best results were being ranked 13th in the medal table at the 1936 Summer Olympics,
and 12th at the 2006 Winter Olympics.
</item 83>

<item 84>
Guilty of Treason
Guilty of Treason is a 1950 American drama film directed by Felix E. Feist and starring Charles Bickford, Bonita Granville and Paul Kelly. Also known by the
alternative title Treason, it is an anti-communist and anti-Soviet film about the story of József Mindszenty, a Roman Catholic cardinal from Hungary. Mindszenty
spoke out against the Nazi occupation of his country during World War II, as well as the later Communist regime. Because of his opposition to the Soviet regime,
Mindszenty was arrested and tortured. After his release, he took refuge in the US Embassy in Budapest for many years, maintaining his support for the Hungarians
who wanted an end to the Russian occupation.
</item 84>

<item 85>
Arnold Schwarzenegger
Schwarzenegger became a naturalized U.S. citizen on September 17, 1983. Shortly before he gained his citizenship, he asked the Austrian authorities for the
right to keep his Austrian citizenship, as Austria does not usually allow dual citizenship. His request was granted, and he retained his Austrian citizenship.
In 2005, Peter Pilz, a member of the Austrian Parliament from the Austrian Green Party, demanded that Parliament revoke Schwarzenegger's Austrian citizenship
due to his decision not to prevent the executions of Donald Beardslee and Stanley Williams, causing damage of reputation to Austria, where the death penalty has
been abolished since 1968. This demand was based on Article 33 of the Austrian Citizenship Act that states: "A citizen, who is in the public service of a
foreign country, shall be deprived of his citizenship, if he heavily damages the reputation or the interests of the Austrian Republic." Pilz claimed that
Schwarzenegger's actions in support of the death penalty (prohibited in Austria under Protocol 13 of the European Convention on Human Rights) had indeed done
damage to Austria's reputation.
</item 85>

<item 86>
Fleur-de-lis
The fleur - de-lis is used by a number of sports teams, especially when it echoes a local flag. This is true with the former Quebec Nordiques National Hockey
League team and the former Montreal Expos Major League Baseball team, the Serie A team Fiorentina, the Bundesliga side SV Darmstadt 98 (also known as Die Lilien
-- The Lilies), the Major League Soccer team the Montreal Impact, the sports teams of New Orleans, Louisiana in the NFL, NBA and the Pacific Coast League, the
Rugby League team Wakefield Trinity Wildcats and the NPSL team Detroit City FC. Marc - André Fleury, a Canadian ice hockey goaltender, has a fleur - de-lis logo
on his mask. The UFC Welterweight Champion from 2006 to 2013, Georges St - Pierre, has a tattoo of the fleur - de-lis on his right calf. The IT University of
Copenhagen's soccer team ITU F.C. has it in their logo. France used the symbol in the official emblem on the 2019 FIFA Women's World Cup
</item 86>

<item 87>
United States Olympic Training Center
The Colorado Springs OTC was the first to be built, and has been the home of the U.S. Olympic Committee since 1978. Its location on the former Ent Air Force
Base was selected for its relatively high elevation, which is often thought to improve training effectiveness. Its facilities include an Olympic - size swimming
pool, an indoor shooting range, the Olympic Training Center Velodrome, two sports centers housing numerous gymnasiums and weight rooms, and a sports science
laboratory, in addition to an athlete center and dining hall, several dormitories, a visitors' center, and the offices of both the USOC and U.S. Paralympics.
</item 87>

<item 88>
51st state
The phrase "51st state" can be used in a positive sense, meaning that a region or territory is so aligned, supportive, and conducive with the United States,
that it is like a U.S. state. It can also be used in a pejorative sense, meaning an area or region is perceived to be under excessive American cultural or
military influence or control. In various countries around the world, people who believe their local or national culture has become too Americanized sometimes
use the term "51st state" in reference to their own countries.
</item 88>

<item 89>
2018 Commonwealth Games
More than 4,400 athletes including 300 para-athletes from 71 Commonwealth Games Associations took part in the event. The Gambia which withdrew its membership
from the Commonwealth of Nations and Commonwealth Games Federation in 2013, was readmitted on 31 March 2018 and participated in the event. With 275 sets of
medals, the games featured 19 Commonwealth sports, including beach volleyball, para triathlon and women's rugby sevens. These sporting events took place at 14
venues in the host city, two venues in Brisbane and one venue each in Cairns and Townsville.
</item 89>

<item 90>
Baseball at the 1984 Summer Olympics
Baseball at the 1984 Summer Olympics was a demonstration sport. Although single exhibition games had been played in conjunction with five previous Olympics, it
was the first time that the sport was officially included in the program, and also the first time that the sport was played in Olympics held in the United
States. Eight teams competed in Los Angeles, California in the tournament. Games were held at Dodger Stadium. Cuba, after winning the gold medal at the 1983 Pan
American Games, was to participate, but did not as a result of the Soviet-led boycott.
</item 90>

<item 91>
Red
The Communist Party of China, founded in 1920, adopted the red flag and hammer and sickle emblem of the Soviet Union, which became the national symbols when the
Party took power in China in 1949. Under Party leader Mao Zedong, the Party anthem became "The East Is Red", and Mao Zedong himself was sometimes referred to as
a "red sun". During the Cultural Revolution in China, Party ideology was enforced by the Red Guards, and the sayings of Mao Zedong were published as a small red
book in hundreds of millions of copies. Today the Communist Party of China claims to be the largest political party in the world, with eighty million members.
</item 91>

<item 92>
United States men's national basketball team
1982) Bronze: (1974, 1990, 1998, 2006) FIBA AmeriCup Appearances 9 Medals Gold: (1992, 1993, 1997, 1999, 2003, 2007, 2017) Silver: (1989) Uniforms Home
Alternate Away First international United States 2 -- 0 Spain (forfeit) Berlin, Germany -- August 7, 1936 Biggest win United States 156 -- 73 Nigeria London,
United Kingdom -- August 2, 2012 Biggest defeat United States 37 -- 62 Soviet Union Santiago, Chile -- January 28, 1959
</item 92>

<item 93>
England national football team
The motif of the England national football team has three lions passant guardant, the emblem of King Richard I, who reigned from 1189 to 1199. The lions, often
blue, have had minor changes to colour and appearance. Initially topped by a crown, this was removed in 1949 when the FA was given an official coat of arms by
the College of Arms; this introduced ten Tudor roses, one for each of the regional branches of the FA. Since 2003, England top their logo with a star to
recognise their World Cup win in 1966; this was first embroidered onto the left sleeve of the home kit, and a year later was moved to its current position,
first on the away shirt.
</item 93>

<item 94>
Member states of NATO
NATO has added new members seven times since its founding in 1949, and since 2017 NATO has had 29 members. Twelve countries were part of the founding of NATO:
Belgium, Canada, Denmark, France, Iceland, Italy, Luxembourg, the Netherlands, Norway, Portugal, the United Kingdom, and the United States. In 1952, Greece and
Turkey became members of the Alliance, joined later by West Germany (in 1955) and Spain (in 1982). In 1990, with the reunification of Germany, NATO grew to
include the former country of East Germany. Between 1994 and 1997, wider forums for regional cooperation between NATO and its neighbors were set up, including
the Partnership for Peace, the Mediterranean Dialogue initiative and the Euro - Atlantic Partnership Council. In 1997, three former Warsaw Pact countries,
Hungary, the Czech Republic, and Poland, were invited to join NATO. After this fourth enlargement in 1999, the Vilnius group of The Baltics and seven East
European countries formed in May 2000 to cooperate and lobby for further NATO membership.
</item 94>

<item 95>
Captain America: The Winter Soldier
Principal photography began on April 1, 2013, at the Raleigh Manhattan Beach Studios in Los Angeles, under the working title Freezer Burn. Scenes taking place
on the Lemurian Star were filmed on the Sea Launch Commander, docked in Long Beach, California. In early May, Dominic Cooper confirmed he would return as Howard
Stark. On May 14, 2013, production moved to Washington, D.C. with filming taking place at the National Mall and the Theodore Roosevelt Bridge. The following
day, Garry Shandling was spotted on set reprising his Iron Man 2 role of Senator Stern. Other filming locations in Washington, D.C. included the Willard Hotel
and Dupont Circle.
</item 95>

<item 96>
Miracle on Ice
The ``Miracle on Ice ''refers to a medal - round game during the men's ice hockey tournament at the 1980 Winter Olympics in Lake Placid, New York, played
between the hosting United States, and the four - time defending gold medalists, the Soviet Union.
</item 96>

<item 97>
Modern display of the Confederate battle flag
The Confederate battle flag was raised over the State House on April 11, 1961 at the request of Representative John May, ostensibly as a part of opening
celebrations of the Confederate War Centennial, according to Dr. Daniel Hollis, an appointed member of the centennial commission. Many historians point out that
the appearance of the flag likely had a more nefarious purpose: to symbolize Southern defiance in the face of a burgeoning Civil Rights Movement. In March 1962,
lawmakers passed a resolution directing the flag be flown over the State House. As Time magazine later noted, the move was ``a states' - rights rebuff to
desegregation. ''
</item 97>

<item 98>
The Times
On 26 July 2012, to coincide with the official start of the London 2012 Olympics and the issuing of a series of souvenir front covers, The Times added the
suffix "of London" to its masthead.
</item 98>

<item 99>
Forged from the Love of Liberty
Patrick S. Castagne composed the words and music of the National Anthem in 1962. Mr Castagne, a renowned West Indian songwriter, was employed at the Trinidad
and Tobago Commission in London. One of his compositions, called ``A Song for the Islands ''or A Song for Federation, was submitted to the West Indies
Federation as a possible anthem.
</item 99>
=== END ITEM id=53035414feb271d8 ===
