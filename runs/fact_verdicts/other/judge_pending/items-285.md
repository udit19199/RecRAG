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

=== ITEM id=5909a002eb0e31f1 ===
Gold sentences and facts:
Sentence 0: The 2018 Winter Olympics , officially known as the XXIII Olympic Winter Games ( French : Les XXIIIèmes Jeux olympiques d'hiver ; Hangul : 제 23 회 동계 올림픽 ; RR : Je - isipsamhoe Donggye Ollimpik ) and commonly known as PyeongChang 2018 ( ( phjʌŋ. tɕhaŋ ) ) , is a major international multi-sport event scheduled to take place from 9 to 25 February 2018 in Pyeongchang County , South Korea .
  Fact 0.0: The 2018 Winter Olympics are officially known as the XXIII Olympic Winter Games.
  Fact 0.1: The French name of the 2018 Winter Olympics is Les XXIIIemes Jeux olympiques d'hiver.
  Fact 0.2: The Hangul name of the 2018 Winter Olympics is 제 23 회 동계 올림픽.
  Fact 0.3: The Revised Romanization name of the 2018 Winter Olympics is Je - isipsamhoe Donggye Ollimpik.
  Fact 0.4: The 2018 Winter Olympics are commonly known as PyeongChang 2018.
  Fact 0.5: The 2018 Winter Olympics is a major international multi-sport event.
  Fact 0.6: The 2018 Winter Olympics is scheduled to take place from 9 to 25 February 2018.
  Fact 0.7: The 2018 Winter Olympics is scheduled to take place in Pyeongchang County, South Korea.
Sentence 1: XXIII Olympic Winter Games Host city Pyeongchang , South Korea Motto Passion . Connected . Korean : 하나 된 열정 . ( Hanadoen Yeoljeong ) Nations participating 90 ( estimated ) Events 102 in 7 sports ( 15 disciplines ) Opening ceremony 9 February ( 31 days from now ) Closing ceremony 25 February Stadium Pyeongchang Olympic Stadium Winter < Sochi 2014 Beijing 2022 > Summer < Rio de Janeiro 2016 Tokyo 2020 >
  Fact 1.0: The XXIII Olympic Winter Games have host city Pyeongchang, South Korea.
  Fact 1.1: The motto of the XXIII Olympic Winter Games is Passion. Connected.
  Fact 1.2: The Korean motto of the XXIII Olympic Winter Games is 하나 된 열정 (Hanadoen Yeoljeong).
  Fact 1.3: An estimated 90 nations are participating in the XXIII Olympic Winter Games.
  Fact 1.4: The XXIII Olympic Winter Games have 102 events in 7 sports with 15 disciplines.
  Fact 1.5: The opening ceremony of the XXIII Olympic Winter Games is on 9 February.
  Fact 1.6: The page states the opening ceremony of the XXIII Olympic Winter Games is 31 days from now.
  Fact 1.7: The closing ceremony of the XXIII Olympic Winter Games is on 25 February.
  Fact 1.8: The stadium of the XXIII Olympic Winter Games is Pyeongchang Olympic Stadium.
  Fact 1.9: The navigation box lists Sochi 2014 and Beijing 2022 as Winter Games.
  Fact 1.10: The navigation box lists Rio de Janeiro 2016 and Tokyo 2020 as Summer Games.

Retrieved items:
<item 1>
The 2018 Winter Olympics featured 102 events across 15 sports. Gangneung Olympic Park hosted men’s hockey, curling, speed skating, short track, and figure
skating; Kwandong Hockey Centre hosted women’s hockey. Four new disciplines were added: snowboard big air, mixed doubles curling, mass-start speed skating, and
mixed-team alpine skiing. The NHL did not pause its season or release players for men’s hockey, citing a dispute over insurance costs.
</item 1>

<item 2>
The XXIII Olympic Winter Games were scheduled for Pyeongchang, South Korea, from 9–25 February 2018, with ceremonies at Pyeongchang Olympic Stadium. The motto
was “Passion. Connected.” (하나 된 열정). Organizers expected about 90 nations to compete in 102 events across seven sports and 15 disciplines. Pyeongchang followed
Sochi 2014 as host and was to be succeeded by Beijing 2022.
</item 2>

<item 3>
2018 Winter Olympics
officially known as the XXIII Olympic Winter Games ( French : Les XXIIIèmes Jeux olympiques d'hiver ; Hangul : 제 23 회 동계 올림픽 ; RR : Je - isipsamhoe Donggye
Ollimpik ) and commonly known as PyeongChang 2018 ( ( phjʌŋ. tɕhaŋ ) ) , is a major international multi-sport event scheduled to take place from 9 to 25
February 2018 in Pyeongchang County , South Korea . The elected host city was announced on 6 July 2011 by the International Olympic Committee ( IOC ) after the
123rd IOC Session in Durban , South Africa . Pyeongchang won its bid on the first round of voting , receiving more votes than both Munich , Germany and Annecy ,
France combined . These will be South Korea 's second Olympic Games and its first Winter Games ; Seoul hosted the Summer Games in 1988 .
</item 3>

<item 4>
2018 Winter Olympics
Poland Portugal Puerto Rico Romania San Marino Serbia Singapore Slovakia Slovenia South Africa South Korea ( host ) Spain Sweden Switzerland Chinese Taipei
Thailand Timor - Leste Togo Turkey Ukraine United States Uzbekistan Calendar ( edit ) All dates are KST ( UTC + 9 ) OC Opening ceremony Event competitions Event
finals EG Exhibition gala CC Closing ceremony February 8th Thu 9th Fri 10th Sat 11th Sun 12th Mon 13th Tue 14th Wed 15th Thu 16th Fri 17th Sat 18th Sun 19th Mon
20th Tue 21st Wed 22nd Thu 23rd Fri 24th Sat 25th Sun Events Ceremonies OC CC N / A Alpine skiing 11 Biathlon 11 Bobsleigh Cross country skiing 12 Curling
Figure skating EG 5 Freestyle skiing 10 Ice hockey Luge Nordic combined Short track speed skating 8 Skeleton Ski jumping Snowboarding 10 Speed skating 14 Total
events 5 7 8 8 6 7 5 9 6 5 7 8 6 8 102 Cumulative total 5 12 20 28 34 41 46 55
</item 4>

<item 5>
2018 Winter Olympics
The 2013 Special Olympics World Winter Games were held in Pyeongchang . The Pyeongchang Organizing Committee for the 2018 Olympic & Paralympic Winter Games
created Pyeongchang WINNERS in 2014 by recruiting university students living in South Korea to spread awareness of the Olympic Games through social networking
services and news articles . Torch relay ( edit ) Main article : 2018 Winter Olympics torch relay Venues ( edit ) Main article : Venues of the 2018 Winter
Olympics and Paralympics Dragon Valley Ski Resort Pyeongchang ( mountain cluster ) ( edit ) Alpensia sports park ( edit ) The Alpensia Resort in Daegwallyeong -
myeon will be the focus of the 2018 Pyeongchang Winter Olympics .
</item 5>

<item 6>
The text lists host cities for three events: Winter Olympics (1972 Sapporo; 1976 Innsbruck; 1980 Lake Placid; 1984 Sarajevo; 1988 Calgary; 1992 Albertville;
1994 Lillehammer; 1998 Nagano; 2002 Salt Lake City; 2006 Turin; 2010 Vancouver; 2014 Sochi; 2018 PyeongChang; 2022
</item 6>

<item 7>
The 2018 Winter Olympics took place in PyeongChang, South Korea, February 9–25, with 102 events across 15 disciplines. New events included snowboard big air and
mixed-team competitions. North Korean athletes participated after negotiations; eligible Russians competed neutrally as Olympic Athletes from Russia following
doping sanctions, while NHL players stayed away. Alina Zagitova won women’s figure skating gold. Bermuda’s sole athlete, Tucker Murphy, finished 104th in
cross-country
</item 7>

<item 8>
The 2018 Winter Olympics in host nation South Korea ran February 8–25 (KST), with 102 medal events across 15 disciplines: alpine skiing (11), biathlon (11),
bobsleigh (3), cross-country skiing (12), curling (3), figure skating (5), freestyle skiing (10), ice hockey (2), luge (4), Nordic combined (3), short track
(8), skeleton (2), ski jumping (4), snow
</item 8>

<item 9>
2018 Winter Olympics
Korean : 하나 된 열정 . ( Hanadoen Yeoljeong ) Nations participating 90 ( estimated ) Events 102 in 7 sports ( 15 disciplines ) Opening ceremony 9 February ( 31 days
from now ) Closing ceremony 25 February Stadium Pyeongchang Olympic Stadium Winter < Sochi 2014 Beijing 2022 > Summer < Rio de Janeiro 2016 Tokyo 2020 >
Pyeongchang Location in South Korea Pyeongchang Winter Olympics Hangul 평창 동계 올림픽 Hanja 平 昌 冬季 올림픽 Revised Romanization Pyeongchang Donggye Ollimpik McCune --
Reischauer P'yŏngch'ang Tonggye Ollimp'ik Part of a series on 2018 Winter Olympics ( show ) Bid process ( bid details ) Venues Torch relay Mascots Broadcasters
Opening ceremony ( flag bearers ) Chronological summary Medal table ( medalists ) World and Olympic records Concerns and controversies Closing ceremony ( flag
bearers ) Paralympics IOC KOC POCOG The 2018 Winter Olympics ,
</item 9>

<item 10>
2018 Winter Olympics
The Gangneung Olympic Park will include the following four venues : Gangneung Hockey Centre -- ice hockey ( men competition ) Gangneung Curling Centre --
curling Gangneung Oval -- speed skating Gangneung Ice Arena -- short track speed skating and figure skating In addition , a stand - alone venue is located on
the grounds of Catholic Kwandong University : Kwandong Hockey Centre -- ice hockey ( women competition ) Sports ( edit ) The 2018 Winter Olympics will feature
102 events in 15 sports . Four new disciplines in existing sports will be introduced in Pyeongchang , including big air snowboarding , mixed doubles curling ,
mass start speed skating , and mixed team alpine skiing . For the first time since 1998 , the National Hockey League will not provide accommodations ( including
a break in the season for all teams during the Olympics ) to allow its players to participate in the men 's ice hockey tournament . The NHL 's decision stemmed
from their demands that the IOC cover the cost of insuring the NHL players who participate in the Games .
</item 10>

<item 11>
2018 Winter Olympics
Louis 1908 London 1912 Stockholm 1916 Berlin 1920 Antwerp 1924 Paris 1928 Amsterdam 1932 Los Angeles 1936 Berlin 1940 Tokyo 1944 London 1948 London 1952
Helsinki 1956 Melbourne 1960 Rome 1964 Tokyo 1968 Mexico City 1972 Munich 1976 Montreal 1980 Moscow 1984 Los Angeles 1988 Seoul 1992 Barcelona 1996 Atlanta 2000
Sydney 2004 Athens 2008 Beijing 2012 London 2016 Rio de Janeiro 2020 Tokyo 2024 Paris 2028 Los Angeles 2032 TBD Winter Games 1924 Chamonix 1928 St. Moritz 1932
Lake Placid 1936 Garmisch - Partenkirchen 1940 Sapporo 1944 Cortina d'Ampezzo 1948 St.
</item 11>

<item 12>
2018 Winter Olympics
1 Official sanctions 10.3. 2 Reaction in Russia 10.3. 3 Criticism 11 See also 12 Notes and references 13 External links Bidding ( edit ) Main article : Bids for
the 2018 Winter Olympics Pyeongchang bid to host both the 2010 and 2014 Winter Olympic Games but lost in the final rounds of voting by three and four votes
respectively . Pyeongchang won its bid for the 2018 Winter Olympic Games in the first round of voting , receiving 63 of the 95 votes cast , giving it the
majority required to be elected host city . Munich also launched a bid to host these Games . Prior to Beijing 's successful 2022 Winter Olympics bid , Munich
would have become the first city to host both the Winter and the Summer Games , having previously hosted the 1972 Summer Olympics , but received 25 votes .
Annecy ( in southeastern France ) launched a bid , but failed to secure public support from local citizens . Their bid received seven votes .
</item 12>

<item 13>
2018 Winter Olympics
The first tasks of the organizing committee were putting together a master plan for the games as well as forming a design for the venues . The IOC Coordination
Commission for the 2018 Winter Olympics made their first visit to Pyeongchang in March 2012 . By then , construction was already underway on the Olympic Village
. In June 2012 , construction began on a high - speed rail line that will connect Pyeongchang to Seoul . Olympic venues 2018 The International Paralympic
Committee met for an orientation with the Pyeongchang 2018 organizing committee in July 2012 . Then - IOC President Jacques Rogge visited Pyeongchang for the
first time in February 2013 . On 27 June 2014 the Pyeongchang Olympic Committee announced their mascot selection contest . The contest ran from 15 September
2014 to 30 September 2014 . The 2013 Special Olympics World Winter Games were held in Pyeongchang .
</item 13>

<item 14>
The XXIII Olympic Winter Games, commonly called PyeongChang 2018, were scheduled for 9–25 February 2018 in Pyeongchang County, South Korea. The IOC awarded the
Games to Pyeongchang in 2011 after it won the first-round vote, defeating Munich and Annecy. They were South Korea’s first Winter Olympics and its second
Olympic Games, following Seoul 1988. Pyeongchang had hosted the 2013 Special Olympics
</item 14>

<item 15>
The 2018 Winter Olympics used Pyeongchang’s mountain venues for ceremonies, skiing, biathlon, Nordic combined, snowboarding, luge, bobsleigh, and skeleton;
Jeongseon for alpine events; and Gangneung’s coastal cluster for ice sports, including hockey, curling, skating, and speed skating. Competition sites included
Alpensia, Yongpyong, Bokwang/Phoenix Snow Park, and Gangneung Olympic Park. The text also
</item 15>

<item 16>
2018 Winter Olympics
Mexico Peru Puerto Rico United States Asia China Hong Kong India Iran Japan Kazakhstan Kyrgyzstan Lebanon Malaysia Mongolia North Korea Pakistan Philippines
Singapore South Korea Chinese Taipei Thailand Timor - Leste Uzbekistan Europe Albania Andorra Armenia Austria Azerbaijan Belarus Belgium Bosnia and Herzegovina
Bulgaria Croatia Cyprus Czech Republic Denmark Estonia Finland France Georgia Germany Great Britain Greece Hungary Iceland Ireland Israel Italy Kosovo Latvia
Liechtenstein Lithuania Luxembourg Macedonia Malta Moldova Monaco Montenegro Netherlands Norway Poland Portugal Romania San Marino Serbia Slovakia Slovenia
Spain Sweden Switzerland Turkey Ukraine Oceania Australia New Zealand Other Olympic Athletes from Russia Venues of the 2018 Winter Olympics Pyeongchang Mountain
Cluster Alpensia Biathlon Centre Cross-Country Centre Ski Jumping Centre Convention Centre IBC Alpensia Sliding Centre Yongpyong Alpine Centre Pyeongchang
Olympic Stadium Pyeongchang Olympic Village Bokwang Phoenix Park Stand - alone venues : Jeongseon Alpine Centre Phoenix Snow Park Gangneung Coastal Cluster
Gangneung Olympic Park Gangneung Curling Centre Gangneung Hockey Centre Gangneung Ice Arena Gangneung Oval Kwandong Hockey Centre Gangneung Olympic Village
Italics indicate non-competition venues .
</item 16>

<item 17>
2018 Winter Olympics
Their bid received seven votes . Host city election ( edit ) Pyeongchang was elected as the host city at the 123rd IOC Session in Durban , earning the necessary
majority of at least 48 votes in just one round of voting . 2018 Winter Olympics bidding results City Nation Votes Pyeongchang South Korea 63 Munich Germany 25
Annecy France 7 Tickets ( edit ) Ticket prices for the 2018 Winter Olympics were announced in April 2016 and went on sale in October 2016 , ranging from ₩
20,000 ( approximately US $ 17 ) to ₩ 900,000 ( US $776 ) . Tickets for the opening and closing ceremonies range from ₩ 220,000 ( US $190 ) to ₩ 1.5 million (
US $1293 ) . The exact prices were determined through market research ; around 50 % of the tickets are expected to cost about ₩ 80,000 ( US $69 ) or less , and
tickets in sports that are relatively unknown in the region , such as biathlon and luge , will be made cheaper in order to encourage attendance .
</item 17>

<item 18>
2018 Winter Olympics
Moritz 1952 Oslo 1956 Cortina d'Ampezzo 1960 Squaw Valley 1964 Innsbruck 1968 Grenoble 1972 Sapporo 1976 Innsbruck 1980 Lake Placid 1984 Sarajevo 1988 Calgary
1992 Albertville 1994 Lillehammer 1998 Nagano 2002 Salt Lake City 2006 Turin 2010 Vancouver 2014 Sochi 2018 Pyeongchang 2022 Beijing 2026 TBD 2030 TBD Ancient
Olympic Games Intercalated Games 1906 Paralympic Games Youth Olympic Games Events at the 2018 Winter Olympics ( PyeongChang , South Korea ) Alpine skiing
Biathlon Bobsleigh Cross-country skiing Curling Figure skating Freestyle skiing Ice hockey men women Luge Nordic combined Short track speed skating Skeleton Ski
jumping Snowboarding Speed skating Nations at the 2018 Winter Olympics in Pyeongchang , South Korea Africa Eritrea Kenya Madagascar Morocco South Africa Togo
Americas Argentina Bermuda Bolivia Brazil Canada Chile Colombia Dominica Ecuador Mexico Peru Puerto Rico United States Asia China Hong Kong India Iran Japan
Kazakhstan Kyrgyzstan Lebanon Malaysia Mongolia
</item 18>

<item 19>
The 2018 Winter Olympics were held in PyeongChang, South Korea, featuring alpine skiing, biathlon, bobsleigh, curling, figure skating, ice hockey, luge,
snowboarding, and other winter sports. Participating nations included countries from Africa, the Americas, and Asia. The text also lists Winter Olympic host
cities from 1952 through 2022, with 2026 and 2030 marked TBD, and references Ancient, Intercalated
</item 19>

<item 20>
2018 Winter Olympics
Numbers in parentheses indicate the number of medal events contested in each sports discipline . Alpine skiing ( 11 ) ( details ) Biathlon ( 11 ) ( details )
Bobsleigh ( 3 ) ( details ) Cross-country skiing ( 12 ) ( details ) Curling ( 3 ) ( details ) Figure skating ( 5 ) ( details ) Freestyle skiing ( 10 ) ( details
) Ice hockey ( 2 ) ( details ) Luge ( 4 ) ( details ) Nordic combined ( 3 ) ( details ) Short track speed skating ( 8 ) ( details ) Skeleton ( 2 ) ( details )
Ski jumping ( 4 ) ( details ) Snowboarding ( 10 ) ( details ) Speed skating ( 14 ) ( details ) Participating national Olympic committees ( edit ) A total of 90
teams have qualified at least one athlete so far ( 89 nations , and the delegation from Russia which will compete under the IOC flag ) . Ecuador , Eritrea ,
Kosovo , Malaysia , and Singapore are scheduled to make their Winter Olympics debut if they decide to participate .
</item 20>
=== END ITEM id=5909a002eb0e31f1 ===

=== ITEM id=c9bb4ae793f24b6a ===
Gold sentences and facts:
Sentence 0: The Nightmare Before Christmas originated in a poem written by Tim Burton in 1982 , while he was working as an animator at Walt Disney Feature Animation . With the success of Vincent in the same year , Walt Disney Studios began to consider developing The Nightmare Before Christmas as either a short film or 30 - minute television special . Over the years , Burton 's thoughts regularly returned to the project , and in 1990 , he made a development deal with Disney . Production started in July 1991 in San Francisco ; Disney released the film through its Touchstone Pictures banner because the studio believed the film would be `` too dark and scary for kids '' .
  Fact 0.0: The Nightmare Before Christmas originated in a poem written by Tim Burton in 1982.
  Fact 0.1: Tim Burton wrote the poem in 1982 while he was working as an animator at Walt Disney Feature Animation.
  Fact 0.2: Walt Disney Studios began to consider developing The Nightmare Before Christmas in the same year as the success of Vincent.
  Fact 0.3: Walt Disney Studios considered developing The Nightmare Before Christmas as either a short film or a 30-minute television special.
  Fact 0.4: Tim Burton's thoughts regularly returned to The Nightmare Before Christmas over the years.
  Fact 0.5: Tim Burton made a development deal with Disney in 1990.
  Fact 0.6: Production of The Nightmare Before Christmas started in July 1991 in San Francisco.
  Fact 0.7: Disney released The Nightmare Before Christmas through its Touchstone Pictures banner.
  Fact 0.8: Disney released the film through Touchstone because the studio believed the film would be 'too dark and scary for kids'.

Retrieved items:
<item 1>
The Nightmare Before Christmas
The 2007 and 2008 reissues earned $14.5 million and $1.1 million , respectively , increasing the film 's total box office gross to $75 million . Critical
response ( edit ) The film initially received positive reviews from critics ; it has since gone on to receive widespread critical acclaim . On Rotten Tomatoes ,
the film holds a rating of 95 % , based on 88 reviews , with an average rating of 8.2 / 10 . The site 's consensus reads , `` The Nightmare Before Christmas is
a stunningly original and visually delightful work of stop - motion animation . '' On Metacritic the film has a score of 77 out of 100 , based on 16 critics ,
indicating `` generally favorable reviews '' . Roger Ebert gave a highly positive review for Nightmare . Ebert believed the film 's visual effects were as
revolutionary as Star Wars , taking into account that Nightmare was `` filled with imagination that carries us into a new world '' . Peter Travers of Rolling
Stone called it a restoration of `` originality and daring to the Halloween genre . This dazzling mix of fun and fright also explodes the notion that animation
is kid stuff.
</item 1>

<item 2>
The Nightmare Before Christmas
`` I think those are some of the most inventive moments in cartoon history , in no way racist , even though he was sometimes a villain . We went with Ken Page ,
who is a black singer , and he had no problem with it '' . Accolades ( edit ) The film was nominated for both the Academy Award for Best Visual Effects and the
Hugo Award for Best Dramatic Presentation . Nightmare won the Saturn Award for Best Fantasy Film , while Elfman won Best Music . Selick and the animators were
also nominated for their work . Elfman was nominated for the Golden Globe Award for Best Original Score . Most recently , the film ranked # 1 on Rotten Tomatoes
' `` Top 25 Best Christmas Movies '' list . The film is recognized by American Film Institute in these lists : 2008 : AFI 's 10 Top 10 : Nominated Animation
Film Possible sequel ( edit ) In 2001 , Disney began to consider producing a sequel , but rather than using stop motion , Disney wanted to use computer
animation . Burton convinced Disney to drop the idea .
</item 2>

<item 3>
The Nightmare Before Christmas
Other songs included are original holiday songs changed to incorporate the theme of the movie . The last song on the list , however , is the soundtrack for the
Disneyland Haunted Mansion Holiday ride . Release ( edit ) Disney decided to release the film under their Touchstone Pictures banner because they thought the
film would be `` too dark and scary for kids '' , Selick remembered . `` Their biggest fear , and why it was kind of a stepchild project , ( was ) they were
afraid of their core audience hating the film and not coming . '' To convey Burton 's involvement and attract a wider audience , Disney marketed the film as Tim
Burton 's The Nightmare Before Christmas . Burton explained that , `` ... it turned more into more of a brand - name thing , it turned into something else ,
which I 'm not quite sure about . '' The film premiered at the New York Film Festival on October 9 , and was given a limited release on October 15 , 1993 ,
before its wide theatrical release on October 29 .
</item 3>

<item 4>
The Nightmare Before Christmas
He created concept art and storyboards for the project in collaboration with Rick Heinrichs , who also sculpted character models ; Burton later showed his and
Heinrichs ' works - in - progress to Henry Selick , also a Disney animator at the time . After the success of Vincent in 1982 , Disney started to consider
developing The Nightmare Before Christmas as either a short film or 30 - minute holiday television special . However , the project 's development eventually
stalled , as its tone seemed `` too weird '' to the company . As Disney was unable to `` offer his nocturnal loners enough scope '' , Burton was fired from the
studio in 1984 , and went on to direct the commercially successful films Beetlejuice and Batman . Director Henry Selick ( left ) and producer Tim Burton ( right
) on the Nightmare Before Christmas set . Over the years , Burton regularly thought about the project . In 1990 , Burton found out that Disney still owned the
film rights . He and Selick committed to produce a full - length film with the latter as director . Disney was looking forward to Nightmare `` to show
capabilities of technical and storytelling achievements that were present in Who Framed Roger Rabbit . ''
</item 4>

<item 5>
The Nightmare Before Christmas
of the King ( 2003 ) Spider - Man 2 ( 2004 ) Batman Begins ( 2005 ) Superman Returns ( 2006 ) Enchanted ( 2007 ) The Curious Case of Benjamin Button ( 2008 )
Watchmen ( 2009 ) Alice in Wonderland ( 2010 ) Harry Potter and the Deathly Hallows -- Part 2 ( 2011 ) Life of Pi ( 2012 ) Her ( 2013 ) The Hobbit : The Battle
of the Five Armies ( 2014 ) Cinderella ( 2015 ) The Jungle Book ( 2016 ) Disney Christmas films Theatrical shorts Empty Socks ( 1927 ) Mickey 's Orphans ( 1931
) Santa 's Workshop ( 1932 ) Mickey 's Good Deed ( 1932 ) The Night Before Christmas ( 1933 ) Broken Toys ( 1935 ) Toy Tinkers ( 1949 ) Pluto 's Christmas Tree
( 1952 ) The Small One ( 1978 ) Mickey 's Christmas Carol ( 1983 ) The Little Matchgirl ( 2006 ) Olaf 's Frozen Adventure ( 2017 ) Theatrical
</item 5>

<item 6>
The Nightmare Before Christmas
Nightmare Before Christmas Behind The Scenes A time lapse of the stop - motion animation process . Tim Burton 's The Nightmare Before Christmas Characters (
Jack Skellington ) Film The Nightmare Before Christmas Video games Oogie 's Revenge The Pumpkin King Kingdom Hearts Music The Nightmare Before Christmas
Nightmare Revisited `` This Is Halloween '' Attraction Haunted Mansion Holiday Portal Films directed by Henry Selick The Nightmare Before Christmas ( 1993 )
James and the Giant Peach ( 1996 ) Monkeybone ( 2001 ) Moongirl ( 2005 ) Coraline ( 2009 ) The Shadow King ( TBA ) Tim Burton Filmography Frequent collaborators
Unproduced projects Tim Burton Productions Directorial works Feature films Pee - wee 's Big Adventure ( 1985 ) Beetlejuice ( 1988 ) Batman ( 1989 ) Edward
Scissorhands ( 1990 ) Batman Returns ( 1992 ) Ed Wood ( 1994 ) Mars Attacks ! ( 1996 ) Sleepy Hollow ( 1999 ) Planet of the Apes ( 2001 ) Big Fish ( 2003 )
Charlie and the Chocolate Factory ( 2005 ) Corpse Bride ( 2005 ) Sweeney Todd : The
</item 6>

<item 7>
The Nightmare Before Christmas
E. Disney Walt Disney Don Hahn Jeffrey Katzenberg John Lasseter Peter Schneider Thomas Schumacher David Stainton Disney 's Nine Old Men Les Clark Marc Davis
Ollie Johnston Milt Kahl Ward Kimball Eric Larson John Lounsbery Wolfgang Reitherman Frank Thomas Related topics History Disney animators ' strike Disney
Renaissance Methods and technologies 12 basic principles of animation Computer Animation Production System Disney Animation : The Illusion of Life Multiplane
camera Documentaries Frank and Ollie ( 1995 ) The Sweatbox ( 2001 ) Dream On Silly Dreamer ( 2005 ) Waking Sleeping Beauty ( 2009 ) Other Disney animation units
Disney Television Animation DisneyToon Studios ( WDAS unit ) Lucasfilm Animation Marvel Animation Pixar Animation Studios Circle 7 ( defunct ) Miscellaneous
Alice Comedies Laugh - O - Gram Studio List of Disney animated shorts List of Disney theatrical animated features unproduced Oswald the Lucky Rabbit Mickey
Mouse ( film series ) Silly Symphonies Once Upon a Time Saturn Award for Best Fantasy Film The Golden Voyage of Sinbad ( 1973 ) Doc Savage : The Man of Bronze (
1974 / 75 ) The Holes ( 1976 ) Oh ,
</item 7>

<item 8>
The Nightmare Before Christmas
This dazzling mix of fun and fright also explodes the notion that animation is kid stuff. ... It 's 74 minutes of timeless movie magic . '' James Berardinelli
stated `` The Nightmare Before Christmas has something to offer just about everyone . For the kids , it 's a fantasy celebrating two holidays . For the adults ,
it 's an opportunity to experience some light entertainment while marveling at how adept Hollywood has become at these techniques . There are songs , laughs ,
and a little romance . In short , The Nightmare Before Christmas does what it intends to : entertain . '' Desson Thomson of The Washington Post enjoyed
stylistic features in common with Oscar Wilde , German Expressionism , the Brothers Grimm and The Cabinet of Dr. Caligari . Michael A. Morrison discusses the
influence of Dr. Seuss ' How the Grinch Stole Christmas ! on the film , writing that Jack parallels the Grinch and Zero parallels Max , the Grinch 's dog .
Philip Nel writes that the film `` challenges the wisdom of adults through its trickster characters '' , contrasting Jack as a `` good trickster '' with Oogie
Boogie , whom he also compares with Dr.
</item 8>

<item 9>
The Nightmare Before Christmas
The release included an audio commentary by Selick and cinematographer Pete Kozachik , a 28 - minute making - of documentary , a gallery of concept art ,
storyboards , test footage and deleted scenes . Burton 's Vincent and Frankenweenie were also included . Both DVDs were non-anamorphic widescreen releases .
Walt Disney Studios Home Entertainment released the film on DVD again ( this time with an anamorphic transfer ) and on Blu - ray Disc ( for the first time ) on
August 26 , 2008 as a two - disc digitally remastered `` collector 's edition '' , but still containing the same special features . Walt Disney Studios Home
Entertainment released The Nightmare Before Christmas on Blu - ray 3D on August 30 , 2011 . The release included a Blu - ray 3D disc , Blu - ray Disc and a DVD
that includes both a DVD and digital copy of the film . Marketing ( edit ) Disney has undertaken an extensive marketing campaign of these characters across many
media . Since 2001 , Disneyland has held a seasonal Nightmare Before Christmas theme for its Haunted Mansion Holiday attraction .
</item 9>

<item 10>
The Nightmare Before Christmas
Filming ( edit ) Selick and his team of animators began production in July 1991 in San Francisco , California with a crew of over 120 workers , utilizing 20
sound stages for filming . Joe Ranft was hired from Disney as a storyboard supervisor , while Eric Leighton was hired to supervise animation . At the peak of
production , 20 individual stages were simultaneously being used for filming . In total , there were 109,440 frames taken for the film . The work of Ray
Harryhausen , Ladislas Starevich , Edward Gorey , Étienne Delessert , Gahan Wilson , Charles Addams , Jan Lenica , Francis Bacon , and Wassily Kandinsky
influenced the filmmakers . Selick described the production design as akin to a pop - up book . In addition , Selick stated , `` When we reach Halloween Town ,
it 's entirely German Expressionism . When Jack enters Christmas Town , it 's an outrageous Dr. Seuss-esque setpiece . Finally , when Jack is delivering
presents in the ' Real World ' , everything is plain , simple and perfectly aligned . ''
</item 10>

<item 11>
The Nightmare Before Christmas
It 's more like a borrow - it - and - give - it - a-weird - twist - kind - of - thing '' . Los Angeles Times . Retrieved September 25 , 2016 . Jump up ^ `` BV
toons up down under '' . Variety . February 18 , 1993 . Retrieved September 26 , 2008 . ^ Jump up to : David Helpern ( December 1994 ) . `` Animated Dreams '' ,
Sight & Sound , pp. 33 -- 37 . Retrieved on September 26 , 2008 . Jump up ^ Jones , Bill ( October 22 , 1993 ) . `` He Kept His Nightmare Alive '' . The Phoenix
Gazette . ^ Jump up to : Scott Collura ( October 20 , 2006 ) . `` The Nightmare Before Christmas 3 - D : 13 Years and Three Dimensions Later '' . IGN .
Retrieved September 27 , 2008 . Jump up ^ `` Nightmare : Truly the Stuff of Dreams '' . Electronic Gaming Monthly ( 53 ) . EGM Media , LLC . December 1993 .
</item 11>

<item 12>
The Nightmare Before Christmas
The Nightmare Before Christmas was reissued by Disney under the Walt Disney Pictures banner and re-released on October 20 , 2006 , with conversion to Disney
Digital 3 - D. Industrial Light & Magic assisted in the process . The film subsequently received annually releases in October 2007 and 2008 . The El Capitan
Theatre in Hollywood , California has been showing the film in 4 - D screenings annually in October , ending on Halloween , since 2010 . The reissues have led
to a reemergence of 3 - D films and advances in RealD Cinema . Home media ( edit ) With years of successful home video sales , Nightmare subsequently achieved
the ranks of a cult film . Touchstone Home Video first released the film on VHS on September 30 , 1994 , and on DVD on December 2 , 1997 . The DVD release
contained no special features . Nightmare was released a second time on October 3 , 2000 as a special edition .
</item 12>

<item 13>
The Nightmare Before Christmas
Burton convinced Disney to drop the idea . `` I was always very protective of Nightmare not to do sequels or things of that kind , '' Burton explained . `` You
know , ' Jack visits Thanksgiving world ' or other kinds of things just because I felt the movie had a purity to it and the people that like it ... Because it
's a mass - market kind of thing , it was important to kind of keep that purity of it . '' The 2004 video game The Nightmare Before Christmas : Oogie 's Revenge
did serve as a sequel of the film , with Capcom 's crew of developers going after Burton for advice , and having the collaboration of the film 's art director ,
Deane Taylor . In 2009 , Selick said he would do a film sequel if he and Burton could create a good story for it . Related media ( edit ) A collectible card
game based on the film called The Nightmare Before Christmas TCG was released in 2005 by NECA . The game was designed by Quixotic Games founder Andrew Parks and
Kez Shlasnger .
</item 13>

<item 14>
The Nightmare Before Christmas
The Nightmare Before Christmas - wikipedia The Nightmare Before Christmas Jump to : navigation , search This article is about the film . For other uses , see
The Nightmare Before Christmas ( disambiguation ) . The Nightmare Before Christmas Theatrical release poster Directed by Henry Selick Produced by Tim Burton
Denise Di Novi Screenplay by Caroline Thompson Story by Michael McDowell ( adaptation ) Based on Story and characters by Tim Burton Starring Chris Sarandon
Danny Elfman Catherine O'Hara William Hickey Glenn Shadix Paul Reubens Ken Page Ed Ivory Music by Danny Elfman Cinematography Pete Kozachik Edited by Stan Webb
Production companies Touchstone Pictures Skellington Productions Distributed by Buena Vista Pictures Release date October 29 , 1993 ( 1993 - 10 - 29 ) Running
time 76 minutes Country United States Language English Budget $18 million Box office $76.2 million The Nightmare Before Christmas ( also known as Tim Burton 's
The Nightmare Before Christmas ) is a 1993 American stop - motion animated musical dark fantasy film directed by Henry Selick , and produced and conceived by
Tim Burton .
</item 14>

<item 15>
The Nightmare Before Christmas
Strictly Cinema . Retrieved September 25 , 2016 . ^ Jump up to : Simpson , Blaise ( October 10 , 1993 ) . `` The Concept : Jack - o ' - Santa : Tim Burton 's
new movie for Disney is n't exactly a steal - Christmas - kind - of - thing . It 's more like a borrow - it - and - give - it - a-weird - twist - kind - of -
thing '' . Los Angeles Times . pp. 1 -- 4 . Jump up ^ Tim Burton , Henry Selick , The Making of Tim Burton 's The Nightmare Before Christmas , 2000 , Walt
Disney Studios Home Entertainment ^ Jump up to : Carr , Jay ( October 17 , 1993 ) . `` Tim Burton 's Big Adventure '' . The Boston Globe . Jump up ^ Thompson ,
Frank T. ( October 14 , 1993 ) . Tim Burton 's The Nightmare Before Christmas : The Film , The Art , The Vision . p. 8 . ISBN 9780786880669 . OCLC 28294626 .
</item 15>

<item 16>
The Nightmare Before Christmas
It tells the story of Jack Skellington , a resident from `` Halloween Town '' who stumbles through a portal to `` Christmas Town '' and decides to celebrate the
holiday , with some dastardly and comical consequences . Danny Elfman wrote the songs and score , and provided the singing voice of Jack . The principal voice
cast also includes Chris Sarandon , Catherine O'Hara , William Hickey , Ken Page , Paul Reubens , and Glenn Shadix . The Nightmare Before Christmas originated
in a poem written by Tim Burton in 1982 , while he was working as an animator at Walt Disney Feature Animation . With the success of Vincent in the same year ,
Walt Disney Studios began to consider developing The Nightmare Before Christmas as either a short film or 30 - minute television special . Over the years ,
Burton 's thoughts regularly returned to the project , and in 1990 , he made a development deal with Disney . Production started in July 1991 in San Francisco ;
Disney released the film through its Touchstone Pictures banner because the studio believed the film would be `` too dark and scary for kids '' .
</item 16>

<item 17>
The Nightmare Before Christmas
Nightmare marked Burton 's third film in a row to have a Christmas setting . Burton could not direct because of his commitment to Batman Returns and he did not
want to be involved with `` the painstakingly slow process of stop motion '' . To adapt his poem into a screenplay , Burton approached Michael McDowell , his
collaborator on Beetlejuice . McDowell and Burton experienced creative differences , which convinced Burton to make the film as a musical with lyrics and
compositions by frequent collaborator Danny Elfman . Elfman and Burton created a rough storyline and two - thirds of the film 's songs . Elfman found writing
Nightmare 's eleven songs as `` one of the easiest jobs I 've ever had . I had a lot in common with Jack Skellington . '' Caroline Thompson still had yet to be
hired to write the screenplay . With Thompson 's screenplay , Selick stated , `` there are very few lines of dialogue that are Caroline 's . She became busy on
other films and we were constantly rewriting , re-configuring and developing the film visually . ''
</item 17>

<item 18>
The Nightmare Before Christmas
ISBN 9780786880669 . OCLC 28294626 . ^ Jump up to : Avins , Mimi ( November 1993 ) . `` Ghoul World '' . Premiere : pp. 24 -- 30 . Retrieved on September 26 ,
2008 . Jump up ^ Topel , Fred ( August 25 , 2008 ) . `` Director Henry Selick Interview -- The Nightmare Before Christmas '' . About.com . Retrieved May 27 ,
2012 . ^ Jump up to : Salisbury , Burton , p. 115 -- 120 ^ Jump up to : Broeske , Pat H. ( January 20 , 1991 ) . `` Dusting Off Burton '' . Los Angeles Times .
Retrieved May 26 , 2012 . Jump up ^ Simpson , Blaise ( October 10 , 1993 ) . `` The Concept : Jack - o ' - Santa : Tim Burton 's new movie for Disney is n't
exactly a steal - Christmas - kind - of - thing .
</item 18>

<item 19>
The Nightmare Before Christmas
EGM Media , LLC . December 1993 . p. 357 . Jump up ^ Henry Selick , Pete Kozachik , DVD audio commentary , 2000 , Walt Disney Studios Home Entertainment Jump up
^ Richard Rickitt , Special Effects : The History and Technique ( Watson - Guptill , 2000 ) , 159 - 160 . Jump up ^ Maureen Furniss , Art in motion : animation
aesthetics ( 1998 ) , 168 . Jump up ^ James Montgomery ( August 28 , 2006 ) . `` Fall Out Boy , Panic , Marilyn Manson Add To New ' Nightmare Before Christmas '
Soundtrack '' . MTV News . Retrieved November 29 , 2008 . Jump up ^ Scott Collura ( October 20 , 2006 ) . `` The Nightmare Before Christmas 3 - D : 13 Years and
Three Dimensions Later '' . IGN . Retrieved September 2 , 2012 . Jump up ^ John Evan Prook ( August 18 , 1993 ) . `` Christmas comes to N.Y. Film Fest '' .
Variety .
</item 19>

<item 20>
The Nightmare Before Christmas
The film was met with both critical and financial success , grossing over $76 million during its initial run . It was nominated for the Academy Award for Best
Visual Effects , a first for an animated film . The film has since been reissued by Walt Disney Pictures , and was re-released annually in Disney Digital 3 - D
from 2006 until 2009 , making it the first stop - motion animated feature to be entirely converted to 3D . Contents ( hide ) 1 Plot 2 Voice cast 3 Production
3.1 Development 3.2 Filming 4 Soundtracks 5 Release 5.1 Home media 5.2 Marketing 6 Reception 6.1 Box office 6.2 Critical response 6.3 Accolades 7 Possible
sequel 8 Related media 9 See also 10 Notes 11 References 12 Further reading 13 External links Plot ( edit ) Halloween Town is a fantasy world filled with
citizens such as deformed monsters , ghosts , ghouls , goblins , zombies , mummies , vampires , werewolves , and witches .
</item 20>
=== END ITEM id=c9bb4ae793f24b6a ===

=== ITEM id=bc30ec5189ab30d1 ===
Gold sentences and facts:
Sentence 0: Saddle Rock Elementary School or simply "Saddle Rock" is an elementary school, comprising grades Kindergarten through 5.
  Fact 0.0: Saddle Rock Elementary School is also called Saddle Rock.
  Fact 0.1: Saddle Rock Elementary School is an elementary school.
  Fact 0.2: Saddle Rock Elementary School comprises grades Kindergarten through 5.
Sentence 1:  It is a public school located in Great Neck, New York, USA as part of the Great Neck School District.
  Fact 1.0: Saddle Rock Elementary School is a public school.
  Fact 1.1: Saddle Rock Elementary School is located in Great Neck, New York, USA.
  Fact 1.2: Saddle Rock Elementary School is part of the Great Neck School District.
Sentence 2: The Great Neck School District is a comprehensive community public school district primarily serving students in Great Neck, New York.
  Fact 2.0: The Great Neck School District is a comprehensive community public school district.
  Fact 2.1: The Great Neck School District primarily serves students in Great Neck, New York.
Sentence 3:  It is Union Free School District Number 7 in the Town of North Hempstead, Nassau County, New York, United States, on Long Island.
  Fact 3.0: The Great Neck School District is Union Free School District Number 7.
  Fact 3.1: The Great Neck School District is in the Town of North Hempstead.
  Fact 3.2: The Great Neck School District is in Nassau County, New York, United States.
  Fact 3.3: The Great Neck School District is on Long Island.

Retrieved items:
<item 1>
Monmouth Heights at Marlboro, New Jersey
Monmouth Heights at Marlboro is an unincorporated community located within Marlboro Township in Monmouth County, New Jersey, United States.

 The housing development was created in the 1960s by Levitt & Sons though some protests occurred by long-time residents of Marlboro Township at the time of its
creation.

 The community is located along New Jersey Route 79 across the highway from Marlboro High School.
</item 1>

<item 2>
Great Neck School District
The Great Neck School District is a comprehensive community public school district primarily serving students in Great Neck, New York.

 It also serves students in some parts of Manhasset and New Hyde Park.

 It is Union Free School District Number 7 in the Town of North Hempstead, Nassau County, New York, United States, on Long Island.
</item 2>

<item 3>
Montefiore New Rochelle Hospital
Montefiore New Rochelle Hospital (formerly Sound Shore Medical Center) is a community-based, teaching hospital located at 16 Guion Place in the city of New
Rochelle, in Westchester County, New York, and affiliated with the Albert Einstein College of Medicine.

 The hospital opened in 1892 as New Rochelle Hospital.

 On November 6, 2013, Sound Shore was acquired by the Bronx-based Montefiore Medical Center, the University Hospital for the Albert Einstein College of
Medicine, was renamed Montefiore New Rochelle Hospital, and became part of the Montefiore Health System.
</item 3>

<item 4>
Saddle Rock Elementary School
Saddle Rock Elementary School or simply "Saddle Rock" is an elementary school, comprising grades Kindergarten through 5.

 It is a public school located in Great Neck, New York, USA as part of the Great Neck School District.

 The school has been recognized by the Blue Ribbon Schools Program.
</item 4>

<item 5>
Ridgefield Park station
Ridgefield Park Station, also known as West Shore Station, was railroad station in Ridgefield Park, New Jersey at the foot of Mount Vernon Street served by the
New York, Susquehanna and Western Railroad (NYSW) and the West Shore Railroad, a division of New York Central (NYCRR) The New York, Ontario and Western Railway
(NYO&W) had running rights along the West Shore and sometimes stopped at Ridgefield Park.

 First opened in 1883 it was one of three passenger stations in the village, the others being the Little Ferry Station to the south and Westview Station to the
north.

 The station house, built at a cost $100,000 opened in 1927.

 Southbound service crossed Overpeck Creek and continued to terminals on the Hudson River waterfront where there was connecting ferry service across the Hudson
River to Manhattan.

 Northbound near Bogota the parallel NYSW and West Shore lines diverge and continue into northern New Jersey, Pennsylviania, and upstate New York.

 Passenger service ended in 1966.
</item 5>

<item 6>
Lanesborough School
Lanesborough School is an independent, preparatory school in Guildford, Surrey.

 The school was established in 1930 and acts as the choir school for Guildford Cathedral.

 Lanesborough is an important feeder school for RGS Guildford.
</item 6>

<item 7>
Great Neck, New York
Great Neck is a region on Long Island, New York, that covers a peninsula on the North Shore of Long Island, which includes the villages of Great Neck, Great
Neck Estates, Great Neck Plaza, and others, as well as an area south of the peninsula near Lake Success and the border territory of Queens.

 The incorporated village of Great Neck had a population of 9,989 at the 2010 census, while the larger Great Neck area comprises a residential community of some
40,000 people in nine villages and hamlets in the town of North Hempstead, of which Great Neck is the northwestern quadrant.

 Great Neck has five ZIP Codes (11020–11024), and one school district.
</item 7>

<item 8>
Old Country Road
Old Country Road is a major east–west thoroughfare through central Nassau County and extending into western Suffolk County on Long Island, New York.

 It serves many of the major shopping centers in central Nassau County including Roosevelt Field Mall.

 The road also forms part of the border between the towns of Hempstead and North Hempstead.

 In Nassau County, Old Country Road is county-maintained as the unsigned County Route 25 (CR 25) west of Round Swamp Road.
</item 8>

<item 9>
St. Mary's High School (Manhasset, New York)
Saint Mary's High School is a private Catholic high school in Manhasset, New York.

 St. Mary's parish is part of the Roman Catholic Diocese of Rockville Centre yet the High School serves families of the Roman Catholic Archdiocese of New York,
the Diocese of Brooklyn and the Diocese of Rockville Centre.

 It is located off Northern Boulevard at 51 Clapham Avenue, Manhasset, near the Miracle Mile.

 St. Mary's Men's Varsity Ice Hockey is the all-time leader in State Championships.
</item 9>

<item 10>
New Jersey Japanese School
The New Jersey Japanese School (ニュージャージー日本人学校 , "Nyūjājī Nihonjin Gakkō" , NJJS) is a Japanese school located in Oakland, New Jersey, United States in the New
York City metropolitan area.

 It is one of the two Japanese day schools operated by the Japanese Educational Institute of New York (JEI; ニューヨーク日本人教育審議会 "Nyūyōku Nihonjin Kyōiku Shingi
Kai"), a nonprofit organization which also operates two Japanese weekend school systems in the New York City area.
</item 10>

<item 11>
North Boone Community Unit School District 200
The current principal is Matt Klett.

 All students who graduate from one of the district elementary schools will consolidate at the fifth grade in one school, called North Boone Upper Elementary
School, whose principal is Mike Greenlee;all students move on to North Boone Middle School, headed by Jeremiah Auble, which educates those in grades seven and
eight.

 The last leg of education this district can provide is to those from grade nine to grade twelve; the facility is called North Boone High School, whose
principal is named Jacob Hubert.

 The current superintendent is Steven Baule.

 The mascot of the district high school is the Viking.
</item 11>

<item 12>
Church of St. Ignatius Loyola (New York City)
Ignatius's School on the north midblock location of 84th Street behind the church and the high school of Loyola School (also 980 Park Avenue) at the northwest
corner of Park Avenue and 83rd Street.

 In addition, another Jesuit high school, Regis High School (55 E 84th Street), occupies the midblock location on the north side of 84th Street.

 The church was added to the National Register of Historic Places on July 24, 1980.
</item 12>

<item 13>
Ellendale, Delaware
Ellendale is a town in Sussex County, Delaware, United States.

 The population was 381 at the 2010 census, an increase of 16.5% since 2000.

 It is part of the Salisbury, Maryland-Delaware Metropolitan Statistical Area.

 Ellendale is the "Gateway to Delaware's Resort Beaches" because it is the town located on U.S. Highway 113, the resort area's westernmost border, and Delaware
Route 16, the resort area's northernmost border with the eastern border being the Delaware Bay and Atlantic Ocean and the southern border being the state line
with Maryland.

 Ellendale is home to the Philadelphia Bible College and the Harbor Christian Academy.
</item 13>

<item 14>
Floral Park, New York
Floral Park is an incorporated village in Nassau County, New York, United States, on Long Island.

 The neighborhood of Floral Park in the New York City borough of Queens, is adjacent to the village.

 The village is at the western border of Nassau County, and is located mainly in the Town of Hempstead, while the section north of Jericho Turnpike is within
the Town of North Hempstead.

 The population as of the US Census of 2010 is 15,863.
</item 14>

<item 15>
Grand Central Parkway
The Grand Central Parkway (GCP) is a 14.61-mile (23.51 km) long parkway that stretches from the Triborough Bridge in New York City to Nassau County on Long
Island.

 At the Queens–Nassau border, it becomes the Northern State Parkway, which runs across the northern part of Long Island through Nassau County and into Suffolk
County, where it ends in Hauppauge.

 The westernmost stretch (from the Triborough Bridge to exit 4) also carries a short stretch of Interstate 278 (I-278).

 The parkway runs through Queens and passes the Cross Island Parkway, Long Island Expressway, LaGuardia Airport and Citi Field, home of the New York Mets.

 The parkway is designated New York State Route 907M (NY 907M), an unsigned reference route.

 Despite its name, the Grand Central Parkway was not named after Grand Central Terminal.
</item 15>

<item 16>
Village School (Great Neck, New York)
Village School (also known as VS) is an American long-established public alternative school.

 It is a member of Coalition of Essential Schools and is located in the village of Great Neck, New York, serving students in grades 8 through 12.

 Village School is one of three high schools in the Great Neck School District, which includes Great Neck North High School and Great Neck South High School.

 Village School offers its 39 students an outdoor education program, college preparatory program, and inclusion of students with disabilities.
</item 16>

<item 17>
New York State Route 108
New York State Route 108 (NY 108) is a 1.72 mi north–south state highway located on the Suffolk County side of the Suffolk–Nassau county line on Long Island,
New York, in the United States.

 It is a spur route connecting NY 25A in Cold Spring Harbor to the Cold Spring Harbor station on the Long Island Rail Road's Port Jefferson Branch via Harbor
Road.

 Harbor Road terminates at an intersection with Woodbury Road, on the Nassau County line, which carries County Route 11 to the east and unsigned County Route 12
to the west.

 NY 108, assigned in the early 1930s, is the shortest state highway on Long Island.
</item 17>

<item 18>
East Lyme High School
East Lyme High School is a high school located in the Flanders Village region of East Lyme, Connecticut.

 It is operated by East Lyme Public Schools.

 The mascot is Sven the Viking.

 Students from the town of Salem, Connecticut in grades 9 through 12 attend high school in East Lyme (as they have no high school of their own); this will be
the case until at least 2016 when the current co-op agreement between the two towns expires.
</item 18>

<item 19>
New Rochelle Harbor (Long Island Sound)
New Rochelle Harbor is the name of a harbor located along Long Island Sound in the city of New Rochelle in Westchester County, New York.

 The Davenport Neck peninsula off the mainland divides New Rochelle's waterfront into two bays; the westerly referred to as New Rochelle Harbor and the easterly
as Echo Bay.
</item 19>

<item 20>
Cayuga Secondary School
Cayuga Secondary School is a secondary school located at 70 Highway 54, Cayuga, Ontario, Canada.

 It is part of the Grand Erie District School Board.

 Cayuga Secondary School opened in 1963 under the name Cayuga Technical and Commercial High School since it did not offer a grade 13 program.

 It earned secondary school status in 1970.

 The students come from J. L. Mitchener, Rainham Central, Seneca Central Seneca Unity and Oneida Central public schools, Caledonia as well as some students from
the Six Nations Reserve and from the Catholic elementary school St. Stephen's.

 The school currently has about 600 students enrolled.

 It is the home of the Warriors Football Team, The team has currently joined "Forces" With one of its two rivals(Hagersville/McKinnon) Hagersville.

 After a previous coach left after the 2015 season the two schools contacted one another and became the "Warricanes"
</item 20>
=== END ITEM id=bc30ec5189ab30d1 ===
