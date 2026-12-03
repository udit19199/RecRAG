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

This file has 6 items.

=== ITEM id=b1e405fa9568fb0e ===
Gold sentences and facts:
Sentence 0: The Palais des Papes in Avignon is the best complete large royal palace, alongside the Royal palace of Olite, built during the 13th and 14th centuries for the kings of Navarre. The Malbork Castle built for the master of the Teutonic order is an example of Brick Gothic architecture. Partial survivals of former royal residences include the Doge's Palace of Venice, the Palau de la Generalitat in Barcelona, built in the 15th century for the kings of Aragon, or the famous Conciergerie, former palace of the kings of France, in Paris.
  Fact 0.0: The Palais des Papes in Avignon is the best complete large royal palace.
  Fact 0.1: The Royal palace of Olite is the best complete large royal palace, alongside the Palais des Papes.
  Fact 0.2: The Palais des Papes and the Royal palace of Olite were built during the 13th and 14th centuries for the kings of Navarre.
  Fact 0.3: The Malbork Castle was built for the master of the Teutonic order.
  Fact 0.4: The Malbork Castle is an example of Brick Gothic architecture.
  Fact 0.5: Partial survivals of former royal residences include the Doge's Palace of Venice.
  Fact 0.6: Partial survivals of former royal residences include the Palau de la Generalitat in Barcelona.
  Fact 0.7: The Palau de la Generalitat in Barcelona was built in the 15th century for the kings of Aragon.
  Fact 0.8: Partial survivals of former royal residences include the Conciergerie in Paris.
  Fact 0.9: The Conciergerie in Paris is a famous former palace of the kings of France.
Sentence 1: Jaulín is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality has a population of 307 inhabitants.
  Fact 1.0: Jaulin is a municipality located in the province of Zaragoza, Aragon, Spain.
  Fact 1.1: According to the 2004 census (INE), Jaulin has a population of 307 inhabitants.
Sentence 2: Martin the Humane (29 July 1356 – 31 May 1410), also called the Elder and the Ecclesiastic, was King of Aragon, Valencia, Sardinia and Corsica and Count of Barcelona from 1396 and King of Sicily from 1409 (as Martin II). He failed to secure the accession of his illegitimate grandson, Frederic, Count of Luna, and with him the rule of the House of Barcelona came to an end.
  Fact 2.0: Martin the Humane was born on 29 July 1356.
  Fact 2.1: Martin the Humane died on 31 May 1410.
  Fact 2.2: Martin the Humane was also called the Elder and the Ecclesiastic.
  Fact 2.3: Martin the Humane was King of Aragon, Valencia, Sardinia and Corsica.
  Fact 2.4: Martin the Humane was Count of Barcelona from 1396.
  Fact 2.5: Martin the Humane was King of Sicily from 1409 (as Martin II).
  Fact 2.6: Martin the Humane failed to secure the accession of his illegitimate grandson, Frederic, Count of Luna.
  Fact 2.7: Martin the Humane's failure to secure the accession of Frederic brought the rule of the House of Barcelona to an end.

Retrieved items:
<item 1>
Museu d'Art Jaume Morera
The Museu d'Art Jaume Morera (Jaume Morera Art Museum) is a museum in Lleida (Catalonia) created by the Diputació de Lleida and the Lleida City Council ("La
Paeria") with the collaboration of the painter Jaume Morera i Galícia. It is the museum of modern and contemporary art of the city of Lleida. Today is
municipally owned and receives financial support from the "Diputació de Lleida" and the Department of Culture of the Generalitat of Catalonia. Its entrance is
free.
</item 1>

<item 2>
Valencia
World-renowned (and city-born) architect Santiago Calatrava produced the futuristic City of Arts and Sciences (Ciutat de les Arts i les Ciències), which
contains an opera house/performing arts centre, a science museum, an IMAX cinema/planetarium, an oceanographic park and other structures such as a long covered
walkway and restaurants. Calatrava is also responsible for the bridge named after him in the centre of the city. The Music Palace (Palau De La Música) is
another noteworthy example of modern architecture in Valencia.
</item 2>

<item 3>
Josep Domènech i Estapà
Catalana de Gas i electricitat building and water tower (1908), the Church of Our Lady of Carmen (Església de la Mare de Déu del Carme) and Carmelite convent
(1910-1921, finished by his son Josep Domènech i Mansana) and Magoria station (1912). He also headed the construction of the Hospital Clínic (1895-1906), based
on a design by Ignasi C. Bartrolí (1881). In the town of Viladrau, he built the Hotel Bofill (1898).
</item 3>

<item 4>
Palau Güell
The Palau Güell (, ) is a mansion designed by the architect Antoni Gaudí for the industrial tycoon Eusebi Güell and built between 1886 and 1888. It is situated
on the Carrer Nou de la Rambla, in the El Raval neighbourhood of the city of Barcelona in Catalonia, Spain. It is part of the UNESCO World Heritage Site "Works
of Antoni Gaudí".
</item 4>

<item 5>
Bellver Castle
In 1931, the Spanish Second Republic gave the castle to the city of Palma, along with the forest surrounding it. It became a museum in 1932, being restored in
1976 to become the city's History museum. Thanks to the parking lot and road built next to the castle, it currently welcomes a great number of visitors. The
main yard is the seat to many different public ceremonies, such as protocollary and cultural acts, and concerts. Due to its location and visibility from the sea
or any other point of the city, it has become one the city's symbols.
</item 5>

<item 6>
Martin of Aragon
Martin the Humane (29 July 1356 – 31 May 1410), also called the Elder and the Ecclesiastic, was King of Aragon, Valencia, Sardinia and Corsica and Count of
Barcelona from 1396 and King of Sicily from 1409 (as Martin II). He failed to secure the accession of his illegitimate grandson, Frederic, Count of Luna, and
with him the rule of the House of Barcelona came to an end.
</item 6>

<item 7>
Jaulín
Jaulín is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality has a population of 307
inhabitants.
</item 7>

<item 8>
Josep Domènech i Estapà
His works in Barcelona include the church of Sant Andreu del Palomar (1881, with Pere Falqués), Teatre Poliorama and Reial Acadèmia de les Ciències (1883),
Palau de la Justícia - Palace of Justice courthouse (1887-1908, with Enric Sagnier i Villavecchia), Palau Montaner, now the Delegación del Gobierno Español
(Delegation of the Spanish Government) in Barcelona (1889-1896, with Lluís Domènech i Montaner), the University of Barcelona's Faculty of Medicine (1904),
Modelo prison (1904, with Salvador Vinyals i Sabaté), the Amparo de Santa Lucía / Empar de Santa Llúcia home for the blind, which eventually became the Museu de
la Ciència de Barcelona, now known as CosmoCaixa Barcelona (1904-1909), the Fabra Observatory (1906), Catalana de Gas i electricitat building and water tower
(1908),
</item 8>

<item 9>
FC Barcelona
After the construction was complete there was no further room for expansion at Les Corts. Back-to-back La Liga titles in 1948 and 1949 and the signing of László
Kubala in June 1950, who would later go on to score 196 goals in 256 matches, drew larger crowds to the games. The club began to make plans for a new stadium.
The building of Camp Nou commenced on 28 March 1954, before a crowd of 60,000 Barça fans. The first stone of the future stadium was laid in place under the
auspices of Governor Felipe Acedo Colunga and with the blessing of Archbishop of Barcelona Gregorio Modrego. Construction took three years and ended on 24
September 1957 with a final cost of 288 million pesetas, 336% over budget.
</item 9>

<item 10>
Valencia
The city went through serious troubles in the mid-fourteenth century. On the one hand were the decimation of the population by the Black Death of 1348 and
subsequent years of epidemics — and on the other, the series of wars and riots that followed. Among these were the War of the Union, a citizen revolt against
the excesses of the monarchy, led by Valencia as the capital of the kingdom — and the war with Castile, which forced the hurried raising of a new wall to resist
Castilian attacks in 1363 and 1364. In these years the coexistence of the three communities that occupied the city—Christian, Jewish and Muslim — was quite
contentious. The Jews who occupied the area around the waterfront had progressed economically and socially, and their quarter gradually expanded its boundaries
at the expense of neighbouring parishes. Meanwhile, Muslims who remained in the city after the conquest were entrenched in a Moorish neighbourhood next to the
present-day market Mosen Sorel. In 1391 an uncontrolled mob attacked the Jewish quarter, causing its virtual disappearance and leading to the forced conversion
of its surviving members to Christianity. The Muslim quarter was attacked during a similar tumult among the populace in 1456, but the consequences were minor.
</item 10>
=== END ITEM id=b1e405fa9568fb0e ===

=== ITEM id=46dc058f97c5398f ===
Gold sentences and facts:
Sentence 0: The Standing Rules of the Senate are the parliamentary procedures adopted by the United States Senate that govern its procedure. The Senate's power to establish rules derives from Article One, Section 5 of the United States Constitution: ``Each House may determine the rules of its proceedings... ''
  Fact 0.0: The Standing Rules of the Senate are the parliamentary procedures adopted by the United States Senate that govern its procedure.
  Fact 0.1: The Senate's power to establish rules derives from Article One, Section 5 of the United States Constitution.
  Fact 0.2: The United States Constitution states: 'Each House may determine the rules of its proceedings.'
Sentence 1: Truman was Vice President under President Franklin D. Roosevelt and was thrust into the presidency following Roosevelt's death. Truman did not garner the same support as the deceased president. Democrats had controlled Congress since 1931, for 16 years, and Roosevelt had been elected to a record four terms in office. The 1946 election resulted in Republicans picking up 55 seats to win majority control. Joseph William Martin, Jr., Republican of Massachusetts, became Speaker of the House, exchanging places with Sam Rayburn, Democrat of Texas, who became the new Minority Leader. The Democratic defeat was the largest since they were trounced in the 1928 pro-Republican wave that brought Herbert Hoover to power.
  Fact 1.0: Truman was Vice President under President Franklin D. Roosevelt.
  Fact 1.1: Truman was thrust into the presidency following Roosevelt's death.
  Fact 1.2: Truman did not garner the same support as the deceased president.
  Fact 1.3: Democrats had controlled Congress since 1931, for 16 years.
  Fact 1.4: Roosevelt had been elected to a record four terms in office.
  Fact 1.5: The 1946 election resulted in Republicans picking up 55 seats to win majority control.
  Fact 1.6: Joseph William Martin, Jr., Republican of Massachusetts, became Speaker of the House.
  Fact 1.7: Joseph William Martin, Jr. exchanged places with Sam Rayburn, Democrat of Texas.
  Fact 1.8: Sam Rayburn became the new Minority Leader.
  Fact 1.9: The Democratic defeat was the largest since they were trounced in the 1928 pro-Republican wave that brought Herbert Hoover to power.
Sentence 2: The Republicans regained the majority of the Senate in the 114th Congress, which started in January 2015; the Republicans had not controlled the Senate since January 2007. They had needed a net gain of at least six seats to obtain a majority. They held all of their seats, and gained nine Democratic - held seats. Republicans defeated five Democratic incumbents:
  Fact 2.0: The Republicans regained the majority of the Senate in the 114th Congress, which started in January 2015.
  Fact 2.1: The Republicans had not controlled the Senate since January 2007.
  Fact 2.2: The Republicans needed a net gain of at least six seats to obtain a majority.
  Fact 2.3: The Republicans held all of their seats.
  Fact 2.4: The Republicans gained nine Democratic-held seats.
  Fact 2.5: Republicans defeated five Democratic incumbents.

Retrieved items:
<item 1>
110th United States Congress
The Democratic Party controlled a majority in both chambers for the first time since the end of the 103rd Congress in 1995. Although the Democrats held fewer
than 50 Senate seats, they had an operational majority because the two independent senators caucused with the Democrats for organizational purposes. No
Democratic - held seats had fallen to the Republican Party in the 2006 elections. Democrat Nancy Pelosi became the first woman Speaker of the House. The House
also received the first Muslim (Keith Ellison) and Buddhist (Hank Johnson and Mazie Hirono) members of Congress.
</item 1>

<item 2>
2002 United States House of Representatives elections
The Elections for the United States House of Representatives on 5 November 2002 was in the middle of President George W. Bush's first term. Although it was a
midterm election, the Republican Party gained a net eight seats, solidifying their majority. Together with gains made in the Senate, it was one of the few
mid-term elections that the party in control of the White House increased their number of seats in the House (the other such mid-term elections were in 1934 and
1998).
</item 2>

<item 3>
Party leaders of the United States House of Representatives
In addition, the minority leader has a number of other institutional functions. For instance, the minority leader is sometimes statutorily authorized to appoint
individuals to certain federal entities; he or she and the majority leader each name three Members to serve as Private Calendar objectors; he or she is
consulted with respect to reconvening the House per the usual formulation of conditional concurrent adjournment resolutions; he or she is a traditional member
of the House Office Building Commission; he or she is a member of the United States Capitol Preservation Commission; and he or she may, after consultation with
the Speaker, convene an early organizational party caucus or conference. Informally, the minority leader maintains ties with majority party leaders to learn
about the schedule and other House matters and forges agreements or understandings with them insofar as feasible.
</item 3>

<item 4>
New Deal
By 1936, the term ``liberal ''typically was used for supporters of the New Deal and`` conservative'' for its opponents. From 1934 to 1938, Roosevelt was
assisted in his endeavors by a ``pro-spender ''majority in Congress (drawn from two - party, competitive, non-machine, progressive and left party districts). In
the 1938 midterm election, Roosevelt and his liberal supporters lost control of Congress to the bipartisan conservative coalition. Many historians distinguish
between a`` First New Deal'' (1933 -- 1934) and a ``Second New Deal ''(1935 -- 1938), with the second one more liberal and more controversial.
</item 4>

<item 5>
1946 United States House of Representatives elections
Truman was Vice President under President Franklin D. Roosevelt and was thrust into the presidency following Roosevelt's death. Truman did not garner the same
support as the deceased president. Democrats had controlled Congress since 1931, for 16 years, and Roosevelt had been elected to a record four terms in office.
The 1946 election resulted in Republicans picking up 55 seats to win majority control. Joseph William Martin, Jr., Republican of Massachusetts, became Speaker
of the House, exchanging places with Sam Rayburn, Democrat of Texas, who became the new Minority Leader. The Democratic defeat was the largest since they were
trounced in the 1928 pro-Republican wave that brought Herbert Hoover to power.
</item 5>

<item 6>
1936 United States presidential election
United States presidential election, 1936 ← 1932 November 3, 1936 1940 → 531 electoral votes of the Electoral College 266 electoral votes needed to win Turnout
61.0% 4.1 pp Nominee Franklin D. Roosevelt Alf Landon Party Democratic Republican Home state New York Kansas Running mate John Nance Garner Frank Knox Electoral
vote 523 8 States carried 46 Popular vote 27,747,636 16,679,543 Percentage 60.8% 36.5% Presidential election results map. Blue denotes those won by Roosevelt /
Garner, red denotes states won by Landon / Knox. Numbers indicate the number of electoral votes allotted to each state. President before election Franklin D.
Roosevelt Democratic Elected President Franklin D. Roosevelt Democratic
</item 6>

<item 7>
Dwight D. Eisenhower
The Democrats gained a majority in both houses in the 1954 election. Eisenhower had to work with the Democratic Majority Leader Lyndon B. Johnson (later U.S.
president) in the Senate and Speaker Sam Rayburn in the House, both from Texas. Joe Martin, the Republican Speaker from 1947 to 1949 and again from 1953 to
1955, wrote that Eisenhower "never surrounded himself with assistants who could solve political problems with professional skill. There were exceptions, Leonard
W. Hall, for example, who as chairman of the Republican National Committee tried to open the administration's eyes to the political facts of life, with
occasional success. However, these exceptions were not enough to right the balance."
</item 7>

<item 8>
114th United States Congress
The One Hundred Fourteenth United States Congress was a meeting of the legislative branch of the United States federal government, composed of the United States
Senate and the United States House of Representatives. It met in Washington, D.C. from January 3, 2015, to January 3, 2017, during the final two full years of
Barack Obama's presidency. The 2014 elections gave the Republicans control of the Senate (and control of both houses of Congress) for the first time since the
109th Congress. With 248 seats in the House of Representatives and 54 seats in the Senate, this Congress began with the largest Republican majority since the
71st Congress of 1929 -- 1931.
</item 8>

<item 9>
Treaty of Versailles
After the Versailles conference, Democratic President Woodrow Wilson claimed that ``at last the world knows America as the savior of the world! ''However, the
Republican Party, led by Henry Cabot Lodge, controlled the US Senate after the election of 1918, and the senators were divided into multiple positions on the
Versailles question. It proved possible to build a majority coalition, but impossible to build a two - thirds coalition that was needed to pass a treaty.
</item 9>

<item 10>
2010 United States House of Representatives elections
Republicans regained control of the chamber they had lost in the 2006 midterm elections, picking up a net total of 63 seats and erasing the gains Democrats made
in 2006 and 2008. Although the sitting U.S. President's party usually loses seats in a midterm election, the 2010 election resulted in the highest loss of a
party in a House midterm election since 1938, and the largest House swing since 1948. This also happened to be the Republicans' largest gain in House seats
since 1938. Republicans gained the most in New York state where they picked up six seats, defeating five incumbents and winning an open Democratic district. The
heavy Democratic Party losses were attributed to anger with President Obama, opposition to the Affordable Care Act, large budget deficits and the weak economy.
This was also the third consecutive midterm election in a president's first term where the Republican Party has made gains in the House of Representatives, as
well as the second consecutive midterm election where party control of the said chamber changed hands.
</item 10>

<item 11>
Party leaders of the United States House of Representatives
The current Minority Leader Nancy Pelosi, of the United States House of Representatives serves as floor leader of the opposition party, and is the counterpart
to the Majority Leader. Unlike the Majority Leader, the Minority Leader is on the ballot for Speaker of the House during the convening of the Congress. If the
Minority Leader's party takes control of the House, and the party officers are all re-elected to their seats, the Minority Leader is usually the party's top
choice for Speaker for the next Congress, while the Minority Whip is typically in line to become Majority Leader. The Minority Leader usually meets with the
Majority Leader and the Speaker to discuss agreements on controversial issues.
</item 11>

<item 12>
Party leaders of the United States House of Representatives
In 1998, with Speaker Newt Gingrich announcing his resignation, both Majority Leader Dick Armey and Majority Whip Tom DeLay did not contest the Speakership
which eventually went to Chief Deputy Whip Dennis Hastert.
</item 12>

<item 13>
Party leaders of the United States House of Representatives
Party leaders and whips of the United States House of Representatives, also known as floor leaders, are elected by their respective parties in a closed - door
caucus by secret ballot. With the Republicans holding a majority of seats and the Democrats holding a minority, the current leaders are: Majority Leader Kevin
McCarthy, Majority Whip Steve Scalise, Minority Leader Nancy Pelosi, and Minority Whip Steny Hoyer.
</item 13>

<item 14>
United States House of Representatives
The presiding officer is the Speaker of the House, who is elected by the members thereof and is therefore traditionally the leader of the controlling party. He
or she and other floor leaders are chosen by the Democratic Caucus or the Republican Conference, depending on whichever party has more voting members. The House
meets in the south wing of the United States Capitol.
</item 14>

<item 15>
Party leaders of the United States House of Representatives
Starting with Republican Nicholas Longworth in 1925, and continued through the Democrats' control of the House from 1931 to 1995, save for Republican majorities
in 1947–49 and 1953–55, all majority leaders have directly ascended to the Speakership brought upon by the retirement of the incumbent. The only exceptions
during this period were Charles A. Halleck who became Republican House leader and Minority Leader from 1959 to 1965, Hale Boggs who died in a plane crash, and
Dick Gephardt who became the Democrats' House leader but as Minority Leader since his party lost control in the 1994 midterm elections. Since 1995, the only
Majority Leader to become Speaker is John Boehner, though indirectly as his party lost control in the 2006 midterms elections. He subsequently served as
Republican House leader and Minority Leader from 2007 to 2011 and then was elected Speaker when the House reconvened in 2011.
</item 15>

<item 16>
2014 United States Senate elections
The Republicans regained the majority of the Senate in the 114th Congress, which started in January 2015; the Republicans had not controlled the Senate since
January 2007. They had needed a net gain of at least six seats to obtain a majority. They held all of their seats, and gained nine Democratic - held seats.
Republicans defeated five Democratic incumbents:
</item 16>

<item 17>
1886 United States House of Representatives elections
Elections to the United States House of Representatives were held in 1886 for Representatives to the 50th Congress, taking place in the middle of President
Grover Cleveland's first term.
</item 17>

<item 18>
44th United States Congress
The Forty-fourth United States Congress was a meeting of the legislative branch of the United States federal government, consisting of the United States Senate
and the United States House of Representatives. It met in Washington, D.C. from March 4, 1875, to March 4, 1877, during the seventh and eighth years of Ulysses
S. Grant's presidency. The apportionment of seats in the House of Representatives was based on the Ninth Census of the United States in 1870. For the first time
since the American Civil War, the House had a Democratic majority. The Senate maintained a Republican majority.
</item 18>

<item 19>
Political party
with power split between Democrats and Republicans. Still coalition governments struggle, sometimes for years, to change policy and often fail altogether, post
World War II France and Italy being prime examples. When one party in a two-party system controls all elective branches, however, policy changes can be both
swift and significant. Democrats Woodrow Wilson, Franklin Roosevelt and Lyndon Johnson were beneficiaries of such fortuitous circumstances, as were Republicans
as far removed in time as Abraham Lincoln and Ronald Reagan. Barack Obama briefly had such an advantage between 2009 and 2011.
</item 19>

<item 20>
Dwight D. Eisenhower
As the 1954 congressional elections approached, and it became evident that the Republicans were in danger of losing their thin majority in both houses,
Eisenhower was among those blaming the Old Guard for the losses, and took up the charge to stop suspected efforts by the right wing to take control of the GOP.
Eisenhower then articulated his position as a moderate, progressive Republican: "I have just one purpose ... and that is to build up a strong progressive
Republican Party in this country. If the right wing wants a fight, they are going to get it ... before I end up, either this Republican Party will reflect
progressivism or I won't be with them anymore."
</item 20>
=== END ITEM id=46dc058f97c5398f ===

=== ITEM id=4eef7dd100840330 ===
Gold sentences and facts:
Sentence 0: WDXQ (1440 AM) is a radio station licensed to Cochran, Georgia, United States. The station is currently owned by John Timms, through licensee Central Georgia Radio LLC. The station's programming is duplicated by FM translator W244CL, operating at 96.7 MHz.
  Fact 0.0: WDXQ (1440 AM) is a radio station licensed to Cochran, Georgia, United States.
  Fact 0.1: WDXQ is currently owned by John Timms.
  Fact 0.2: WDXQ is owned through licensee Central Georgia Radio LLC.
  Fact 0.3: WDXQ's programming is duplicated by FM translator W244CL.
  Fact 0.4: FM translator W244CL operates at 96.7 MHz.
Sentence 1: ``The Devil Went Down to Georgia ''Single by Charlie Daniels from the album Million Mile Reflections B - side`` Rainbow Ride'' Released May 21, 1979 Genre Bluegrass, country, country rock Length 3: 34 Label Epic Songwriter (s) Charlie Daniels Tom Crain ``Taz ''DiGregorio Fred Edwards Charles Hayward James W. Marshall Producer (s) John Boylan Charlie Daniels singles chronology`` Trudy'' (1978) ``The Devil Went Down to Georgia ''(1979)`` Mississippi'' (1979) ``Trudy ''(1978)`` The Devil Went Down to Georgia'' (1979) ``Mississippi ''(1979)
  Fact 1.0: 'The Devil Went Down to Georgia' is a single by Charlie Daniels from the album Million Mile Reflections.
  Fact 1.1: The B-side of 'The Devil Went Down to Georgia' is 'Rainbow Ride'.
  Fact 1.2: 'The Devil Went Down to Georgia' was released May 21, 1979.
  Fact 1.3: 'The Devil Went Down to Georgia' has the genres bluegrass, country and country rock.
  Fact 1.4: 'The Devil Went Down to Georgia' has a length of 3:34.
  Fact 1.5: 'The Devil Went Down to Georgia' is on the Epic label.
  Fact 1.6: The songwriters of 'The Devil Went Down to Georgia' are Charlie Daniels, Tom Crain, Taz DiGregorio, Fred Edwards, Charles Hayward and James W. Marshall.
  Fact 1.7: The producers of 'The Devil Went Down to Georgia' are John Boylan and Charlie Daniels.
  Fact 1.8: Charlie Daniels' singles chronology lists 'Trudy' (1978), then 'The Devil Went Down to Georgia' (1979), then 'Mississippi' (1979).

Retrieved items:
<item 1>
Wild Thing (Tone Lōc song)
``Wild Thing ''Single by Tone Lōc from the album Lōc - ed After Dark Released January 1989 Recorded Genre Rap rock Length 4: 23 Label Delicious Vinyl Songwriter
(s) Anthony Terrell Smith, Matt Dike, Marvin Young Producer (s) Matt Dike, Michael Ross Tone Lōc singles chronology`` Wild Thing'' (1989) ``Funky Cold Medina
''(1989)`` Wild Thing'' (1989) ``Funky Cold Medina ''(1989)
</item 1>

<item 2>
I Sang Dixie
"I Sang Dixie" is a song written and recorded by American country music artist Dwight Yoakam. It was released in October 1988 as the second single from his
album "Buenas Noches from a Lonely Room". In 1989, "I Sang Dixie" went to number one on the US Country chart.
</item 2>

<item 3>
Blues
The bassist and prolific songwriter and composer Willie Dixon played a major role on the Chicago blues scene. He composed and wrote many standard blues songs of
the period, such as ``Hoochie Coochie Man '',`` I Just Want to Make Love to You'' (both penned for Muddy Waters) and, ``Wang Dang Doodle ''and`` Back Door Man''
for Howlin 'Wolf. Most artists of the Chicago blues style recorded for the Chicago - based Chess Records and Checker Records labels. Smaller blues labels of
this era included Vee - Jay Records and J.O.B. Records. During the early 1950s, the dominating Chicago labels were challenged by Sam Phillips' Sun Records
company in Memphis, which recorded B.B. King and Howlin 'Wolf before he moved to Chicago in 1960. After Phillips discovered Elvis Presley in 1954, the Sun label
turned to the rapidly expanding white audience and started recording mostly rock' n 'roll.
</item 3>

<item 4>
Pauvres Diables
"Pauvres Diables" is a song by Julio Iglesias recorded in 1979. The song is also commonly known as "Vous les femmes" based on the opening lyrics. The song was
also recorded in Spanish language by Iglesias as "Pobre diablo".
</item 4>

<item 5>
Write This Down (band)
Write This Down is an American Christian rock band from Minneapolis, Minnesota. Formed in 2005, the band consists of vocalists and guitarists Nate Rockwell and
Mike Kuwica, bassist Nick Lombardo and drummer Chad Nichols. Their music has been featured on Internet-based radio stations, receiving regular rotation on
RadioU and ChristianRock.Net. On May 10, 2010, their album, "Write This Down", peaked at No. 45 on "Billboard's" Christian Albums chart.
</item 5>

<item 6>
Dear God (XTC song)
"Dear God" is a song written by Andy Partridge of the English rock band XTC, first released as a non-album single with the A-side "Grass". It was inspired by a
series of books with the same title, seen by Partridge as exploitation of children. The song was originally intended for the album "Skylarking", but left off
due to concerns from Partridge and Virgin Records. After college radio DJs across America picked up the song, US distributor Geffen Records recalled and
re-pressed "Skylarking" with the track included.
</item 6>

<item 7>
You Were on My Mind
``You Were on My Mind ''is a popular song written by Sylvia Fricker in 1962 in a bathtub in a suite at the Hotel Earle in Greenwich Village. She wrote it in the
bathroom because`` it was the only place... the cockroaches would not go''. It was originally performed by Fricker and her then husband - to - be Ian Tyson as
the duo Ian & Sylvia and they recorded it for their 1964 album, Northern Journey. It was published in sheet form by M. Witmark & Sons of New York City in 1965.
In 1965 the song was covered in an up - tempo version, with slightly altered lyrics and melody by the California pop quintet We Five. Their recording reached #
3 on the Billboard Hot 100 chart in September 1965 and topped the Billboard easy listening chart for five weeks. Billboard ranked the record as the No. 4 song
of 1965. The performance by We Five is noteworthy for the gradual buildup in intensity, starting off somewhat flowing and gentle, increasing in intensity in the
third stanza and remaining so through the fourth stanza. The fifth and final stanza starts off gently and concludes very intensely, ending with a series of
guitar chords.
</item 7>

<item 8>
Theme from The Dukes of Hazzard (Good Ol' Boys)
``Theme from The Dukes of Hazzard (Good Ol 'Boys) ''Single by Waylon Jennings from the album Music Man B - side`` It's Alright'' Released August 1980 Format 7
''Recorded 1980 Genre Country Length 2: 06 Label RCA 12067 Songwriter (s) Waylon Jennings Producer (s) Richie Albright Waylon Jennings singles chronology
``Clyde'' (1980)`` Theme from The Dukes of Hazzard (Good Ol' Boys) ''(1980) ``Storms Never Last'' (1981)`` Clyde ''(1980) ``Theme from The Dukes of Hazzard
(Good Ol 'Boys)'' (1980)`` Storms Never Last ''(duet with Jessi Colter) (1981)
</item 8>

<item 9>
WWNQ
WWNQ is a radio station licensed to Forest Acres, South Carolina, serving the Columbia, South Carolina market. Owned by Midlands Media Group LLC, the station
broadcasts a country music format branded as 94.3 The Dude.
</item 9>

<item 10>
Paint It Black
The song plays during the end credits of the films Full Metal Jacket and The Devil's Advocate. In TV, it was used as the opening theme song to the series Tour
of Duty and for the end credits to part five of The Vietnam War documentary series. It was featured in the Call of Duty: Black Ops III and The Mummy trailers.
The Pittsburgh Pirates of Major League Baseball use the song as part of their ``Black Out ''promotions. An orchestral arrangement of the song has been used in
multiple episodes of the TV series Westworld. R&B singer Ciara would later cover the song for the soundtrack of the 2015 film The Last Witch Hunter.
</item 10>

<item 11>
Play That Funky Music
``Play That Funky Music ''Single by Wild Cherry from the album Wild Cherry B - side`` The Lady Wants Your Money'' Released April 1976 Format 7 - inch single
Genre Funk rock Length 5: 00 (album version) 3: 12 (single version) Label Epic Songwriter (s) Rob Parissi Producer (s) Rob Parissi Wild Cherry singles
chronology ``Get Down ''(1973)`` Play That Funky Music'' (1976) ``Baby Do n't You Know ''(1977)`` Get Down'' (1973) ``Play That Funky Music ''(1976)`` Baby Do
n't You Know'' (1977)
</item 11>

<item 12>
Fire (Arthur Brown song)
``Fire ''is a 1968 song written by Arthur Brown, Vincent Crane, Mike Finesilver and Peter Ker. Performed by The Crazy World of Arthur Brown, it was released as
a single and on the band's debut album, also called The Crazy World of Arthur Brown. The single reached no. 1 in the United Kingdom (in August 1968) and in
Canada. In October, it reached No. 2 in the United States Billboard charts and No. 19 in Australia. It also reached No. 3 in Germany, No. 4 in France, No. 6 in
the Netherlands, No. 7 in Austria, No. 8 in Ireland, and No. 18 in Finland.`` Fire'' sold over one million copies, and was awarded a gold disc.
</item 12>

<item 13>
WDXQ
WDXQ (1440 AM) is a radio station licensed to Cochran, Georgia, United States. The station is currently owned by John Timms, through licensee Central Georgia
Radio LLC. The station's programming is duplicated by FM translator W244CL, operating at 96.7 MHz.
</item 13>

<item 14>
The Devil Went Down to Georgia
The song is written in the key of D minor. Vassar Clements originally wrote the basic melody an octave lower, in a tune called ``Lonesome Fiddle Blues
''released on Clements' self - titled 1975 album on which Charlie Daniels played guitar. The Charlie Daniels Band moved it up an octave and put words to it. The
song's verses are closer to being spoken rather than sung (i.e., recitation), and tell the story of a boy named Johnny, in a variant on the classic deal with
the Devil. The performances of Satan and Johnny are played as instrumental bridges. The song was the band's biggest hit, reaching number three on the Billboard
Hot 100. It is featured in the 1980 film Urban Cowboy, whose choreographer, Patsy Swayze, claims that she set the song's tempo.`` How fast can you dance it?''
Daniels asked. ``How fast can you play it? ''Swayze replied, but considering that the song was recorded in December 1978 and Urban Cowboy was filmed in 1979, it
would have been impossible for Swayze to set the recorded song's tempo.
</item 14>

<item 15>
The Devil Went Down to Georgia
``The Devil Went Down to Georgia ''Single by Charlie Daniels from the album Million Mile Reflections B - side`` Rainbow Ride'' Released May 21, 1979 Genre
Bluegrass, country, country rock Length 3: 34 Label Epic Songwriter (s) Charlie Daniels Tom Crain ``Taz ''DiGregorio Fred Edwards Charles Hayward James W.
Marshall Producer (s) John Boylan Charlie Daniels singles chronology`` Trudy'' (1978) ``The Devil Went Down to Georgia ''(1979)`` Mississippi'' (1979) ``Trudy
''(1978)`` The Devil Went Down to Georgia'' (1979) ``Mississippi ''(1979)
</item 15>

<item 16>
Whiskey River
"Whiskey River" is a song co-written and recorded by American country music singer Johnny Bush. He released the song in 1972 through RCA Victor and included it
on his album "Whiskey River". Bush later re-recorded the song in 1981 and released it through the Delta label, with "When My Conscience Hurts the Most" on the
b-side.
</item 16>

<item 17>
DeSoto Records
DeSoto Records is an American record label based in Washington, D.C. Founded in 1989, it is run by Bill Barbot and Kim Coletta, both formerly of the band
Jawbox. It was first founded by members of the band Edsel to release their first single, "My Manacles". Jawbox next used the name DeSoto for their first EP. It
has released over 40 records, 7" singles, CDs, and LP vinyl records. It is distributed by Fontana Distribution.
</item 17>

<item 18>
The Needle and the Damage Done
``The Needle and the Damage Done ''is a song by Neil Young that describes the destruction caused by the heroin addiction of musicians he knew. Though not
specifically about him, the song was inspired by the heroin addiction of his friend and Crazy Horse bandmate Danny Whitten. It previews the theme of the
Tonight's the Night album that reflects Young's grief over the heroin overdose and death of both Whitten and Bruce Berry, a roadie for Young and Crazy Horse.
</item 18>

<item 19>
That's All Right
Elvis Presley's version was recorded in July 1954. Its catalogue number was Sun 209. The label reads ``That's All Right ''(omitting`` Mama'' from the original
title), and names the performers as Elvis Presley, Scotty and Bill. Arthur Crudup was credited as the composer on the label of Presley's single, but even after
legal battles into the 1970s, was reportedly never paid royalties. An out - of - court settlement was supposed to pay Crudup an estimated $60,000 in back
royalties, but never materialized. Crudup had used lines in his song that had been present in earlier blues recordings, including Blind Lemon Jefferson's 1926
song ``That Black Snake Moan ''.
</item 19>

<item 20>
Smokey and the Bandit
The theme music, ``East Bound and Down '', was sung and co-written by Reed (credited under his birth name, Jerry Hubbard) and Dick Feller. It became Reed's
signature song and is found on multiple albums, including Country Legends and his live album Jerry Reed: Live Still. In 1991 it was arranged for orchestra by
Crafton Beck and recorded by Erich Kunzel and the Cincinnati Pops Orchestra for their album Down on the Farm. Several other groups, such as US rock band Tonic,
have also covered it. Reed also penned and performed the song for the opening credits, entitled`` The Legend'', which tells of some of The Bandit's escapades
prior to the events of the film, and the ballad ``The Bandit '', which features in several versions in the movie and on the soundtrack. Reed's hit
notwithstanding, Bill Justis is the first name on the credits for the soundtrack as he composed and arranged original music throughout the film. Musicians such
as Beegie Adair and George Tidwell played on the soundtrack as part of long careers in music.
</item 20>
=== END ITEM id=4eef7dd100840330 ===

=== ITEM id=b30688ef71ff5728 ===
Gold sentences and facts:
Sentence 0: Senica District ("okres Senica") is a district in the Trnava Region of western Slovakia. The district is relatively rich in natural resources oil, gas, lignite. It is industrial district, in the late period had been established here new industrial facilities. Senica District in its present borders had been established in 1996. Administrative, cultural and economic center is its seat and largest town Senica. In Senica District is located spa Smrdáky and of cultural importance is also basilica in Šaštín.
  Fact 0.0: Senica District ("okres Senica") is a district in the Trnava Region of western Slovakia.
  Fact 0.1: Senica District is relatively rich in natural resources: oil, gas, lignite.
  Fact 0.2: Senica District is an industrial district.
  Fact 0.3: In the late period, new industrial facilities were established in Senica District.
  Fact 0.4: Senica District in its present borders was established in 1996.
  Fact 0.5: The administrative, cultural and economic center of Senica District is its seat and largest town, Senica.
  Fact 0.6: The spa Smrdáky is located in Senica District.
  Fact 0.7: The basilica in Šaštín is located in Senica District and is of cultural importance.
Sentence 1: Heinrich Gross, writing also as Henri Gross (born Szenicz, Hungarian Kingdom, now Senica, Slovakia, November 6, 1835; died 1910), was a German rabbi. He was a pupil in rabbinical literature of Judah Aszod.
  Fact 1.0: Heinrich Gross, also writing as Henri Gross, was born Szenicz in the Hungarian Kingdom, now Senica, Slovakia, on November 6, 1835.
  Fact 1.1: Heinrich Gross died in 1910.
  Fact 1.2: Heinrich Gross was a German rabbi.
  Fact 1.3: Heinrich Gross was a pupil in rabbinical literature of Judah Aszod.

Retrieved items:
<item 1>
Graph query row:
place: Senica
administrative_entity: Senica District
kind: district
</item 1>

<item 2>
Isenburg-Arnfels
Isenburg-Arnfels was the name of a state of the Holy Roman Empire, located in the Bad Hönningen area in modern Rhineland-Palatinate, Germany.
</item 2>

<item 3>
Heinrich Gross (rabbi)
Heinrich Gross, writing also as Henri Gross (born Szenicz, Hungarian Kingdom, now Senica, Slovakia, November 6, 1835; died 1910), was a German rabbi. He was a
pupil in rabbinical literature of Judah Aszod.
</item 3>

<item 4>
Isenburg-Wied
Isenburg-Wied was the name of a state of the Holy Roman Empire, based around Neuwied in modern Rhineland-Palatinate, Germany. It was renamed from
Isenburg-Braunsberg in 1388, and was superseded by Wied in 1462.
</item 4>

<item 5>
Wittenberg (district)
Wittenberg is a district () in the east of Saxony-Anhalt, Germany. Neighboring districts are (from west clockwise) Anhalt-Bitterfeld, the district-free city of
Dessau-Roßlau, the districts of Potsdam-Mittelmark, Teltow-Fläming and Elbe-Elster in Brandenburg, and the district of Nordsachsen in the Free State of Saxony.
</item 5>

<item 6>
Augsburg-Oberhausen
Oberhausen is one of the seventeen "Planungsräume" (English: Planning district, singular "Planungsraum") of Augsburg, Bavaria, Germany. Located in the
northwestern portion of the city, it is home to 23,510 residents as of January 1, 2006, making it one of the larger planning districts in terms of population.
Contained within Oberhausen are five "Stadtbezirke" (English: ward, singular "Stadtbezirk.") The second largest river in Augsburg, the Wertach River, flows
through Oberhausen.
</item 6>

<item 7>
List of territorial entities where German is an official language
370 32,075 (85.8%) 5,200 (13.9%) De jure sole nationwide official language Total 109,787,669 87,875,432 9,368,946 Total speakers: 97,244,378
</item 7>

<item 8>
Kassel
Kassel (; spelled Cassel until 1928) is a city located on the Fulda River in northern Hesse, Germany. It is the administrative seat of the Regierungsbezirk
Kassel and the district of the same name and had 200,507 inhabitants in December 2015. The former capital of the state of Hesse-Kassel has many palaces and
parks, including the Bergpark Wilhelmshöhe, which is a UNESCO World Heritage Site. Kassel is also known for the "documenta" exhibitions of contemporary art.
Kassel has a public university with 25,000 students (2018) and a multicultural population (39% of the citizens in 2017 had a migration background).
</item 8>

<item 9>
Reuss-Ebersdorf
Following the death of Count Heinrich X of Reuss-Lobenstein in 1671, Reuss-Lobenstein was ruled jointly by his three sons Heinrich III, Heinrich VIII and
Heinrich X. In 1678 Reuss-Lobenstein was partitioned with Heinrich III remaining Count of Reuss-Lobenstein, Heinrich VIII becoming Count of Reuss-Hirschberg and
Heinrich X becoming the Count of Reuss-Ebersdorf.
</item 9>

<item 10>
Hans Jacob Hess
John Jacob Hess was born in Wald, Zurich, Switzerland on May 17, 1584 to Hans Heinrich Hess, a bailiff, (1534–1587) and Adelheid Kuntz (1546–1585). He had eight
older full siblings: Margaretha, Christian, Matheus, Hans, Elsy, Margaretha, Heinrich, and Dorothea; five older half-siblings from his father's first two
marriages: Adelheid, Barbara, Veronica, Catharina and Anna; and one younger half-brother, Hans, from his father's fourth marriage.
</item 10>
=== END ITEM id=b30688ef71ff5728 ===

=== ITEM id=c5f3414f387125f1 ===
Gold sentences and facts:
Sentence 0: The capital and seat of the provincial government is Haarlem, and the province's largest city is the Netherlands' capital Amsterdam. The King's Commissioner of North Holland is Johan Remkes, serving since 2010. There are 51 municipalities and three (including parts of) water boards in the province.
  Fact 0.0: The capital and seat of the provincial government of North Holland is Haarlem.
  Fact 0.1: The largest city of North Holland is Amsterdam.
  Fact 0.2: Amsterdam is the Netherlands' capital.
  Fact 0.3: The King's Commissioner of North Holland is Johan Remkes.
  Fact 0.4: Johan Remkes has served as King's Commissioner of North Holland since 2010.
  Fact 0.5: North Holland has 51 municipalities.
  Fact 0.6: North Holland has three (including parts of) water boards.
Sentence 1: Schermer is a former municipality in the Netherlands, in the province of North Holland. The name came from ""skir mere"", which means "bright lake" (ref. Groenedijk, 2000). Since 2015 it has been a part of Alkmaar.
  Fact 1.0: Schermer is a former municipality in the Netherlands.
  Fact 1.1: Schermer is in the province of North Holland.
  Fact 1.2: The name Schermer came from 'skir mere'.
  Fact 1.3: 'Skir mere' means 'bright lake'.
  Fact 1.4: Since 2015 Schermer has been a part of Alkmaar.

Retrieved items:
<item 1>
Herbesthal railway station
Herbesthal railway station was the Prussian/German frontier station on the main railway from Germany into Belgium between 1843 and 1920. It opened to rail
traffic on 15 October 1843, and was thereby the oldest railway station frontier crossing in the world. It lost its border status on 10 January 1920, however, as
a result of changes mandated in the Treaty of Versailles, which left Herbesthal more than 10 km (6 miles) inside Belgium.
</item 1>

<item 2>
Bergen, North Holland
Bergen () is a municipality and a town in the Netherlands, in the province of North Holland. Its North Sea beaches make it a popular destination for tourists.
In 2001, the municipality was formed from a merger of the former municipalities of Egmond, Schoorl, and the smaller community of Bergen proper that had existed
since 1811.
</item 2>

<item 3>
J. William Schickel
J. William Schickel, FAIA, (1850–1907) known professionally as William Schickel, was a German-American architect and founder of the New York architectural firm
of Schickel & Ditmars.
</item 3>

<item 4>
Gallia Belgica
Provincia Belgica Province of the Roman Empire 22 BC -- 5th century Capital Durocortorum (modern Reims) Augusta Treverorum (modern Trier) Historical era
Antiquity Established after the Gallic Wars 22 BC Ended with Frankish Kingdoms 5th century Today part of Belgium France Luxembourg Germany < 90 Netherlands < 90
</item 4>

<item 5>
Sleen
Sleen is a village in Drenthe, Netherlands of about 2500 people. Sleen has been inhabited for centuries. Much ancient history can be found in the area,
particularly in the forests (which are planted, though). At birth and during the Republiek der Zeven Verenigde Nederlanden (Republic of the Seven United
Netherlands (1581–1795)). Sleen became the capital of one of the six “dingspels” (administrative areas) of Drenthe. When Drenthe was recognised as a province,
Sleen became a municipality capital, before it merged into the municipality of Coevorden.
</item 5>

<item 6>
Isenburg-Arnfels
Isenburg-Arnfels was the name of a state of the Holy Roman Empire, located in the Bad Hönningen area in modern Rhineland-Palatinate, Germany.
</item 6>

<item 7>
Wes Schulmerich
Edward Wesley Schulmerich (August 21, 1901 – June 26, 1985) was an American Major League Baseball player from the state of Oregon. A native of the state, he
played baseball and football at what is now Oregon State University where he participated in three sports. On the football team, he played three positions and
earned the nickname of Ironhorse and all-conference honors. In baseball, he was a right-handed outfielder and after leaving school started his professional
career in the minor leagues. Schulmerich then became the first player from the school to make it to the Major Leagues, playing for three teams in the early
1930s. He is a member of the Oregon State University Sports Hall of Fame and the Oregon Sports Hall of Fame.
</item 7>

<item 8>
Philadelphia
Europeans came to the Delaware Valley in the early 17th century, with the first settlements founded by the Dutch, who in 1623 built Fort Nassau on the Delaware
River opposite the Schuylkill River in what is now Brooklawn, New Jersey. The Dutch considered the entire Delaware River valley to be part of their New
Netherland colony. In 1638, Swedish settlers led by renegade Dutch established the colony of New Sweden at Fort Christina (present day Wilmington, Delaware) and
quickly spread out in the valley. In 1644, New Sweden supported the Susquehannocks in their military defeat of the English colony of Maryland. In 1648, the
Dutch built Fort Beversreede on the west bank of the Delaware, south of the Schuylkill near the present-day Eastwick section of Philadelphia, to reassert their
dominion over the area. The Swedes responded by building Fort Nya Korsholm, named New Korsholm after a town that is now in Finland.
</item 8>

<item 9>
Lisberg
Lisberg is a community in Bavaria, Germany. It is in the Upper Franconian district of Bamberg and a member of the administrative community
("Verwaltungsgemeinschaft") of Lisberg, lying in the Steigerwald (forest).
</item 9>

<item 10>
Belprahon
Belprahon is a municipality in the Jura bernois administrative district in the canton of Bern in Switzerland. It is located in the French-speaking part of the
canton in the Jura mountains.
</item 10>

<item 11>
Thuringia
Some reordering of the Thuringian states occurred during the German Mediatisation from 1795 to 1814, and the territory was included within the Napoleonic
Confederation of the Rhine organized in 1806. The 1815 Congress of Vienna confirmed these changes and the Thuringian states' inclusion in the German
Confederation; the Kingdom of Prussia also acquired some Thuringian territory and administered it within the Province of Saxony. The Thuringian duchies which
became part of the German Empire in 1871 during the Prussian-led unification of Germany were Saxe-Weimar-Eisenach, Saxe-Meiningen, Saxe-Altenburg,
Saxe-Coburg-Gotha, Schwarzburg-Sondershausen, Schwarzburg-Rudolstadt and the two principalities of Reuss Elder Line and Reuss Younger Line. In 1920, after World
War I, these small states merged into one state, called Thuringia; only Saxe-Coburg voted to join Bavaria instead. Weimar became the new capital of Thuringia.
The coat of arms of this new state was simpler than they had been previously.
</item 11>

<item 12>
County of Ravensberg
After the War of the Jülich succession, in the Treaty of Xanten in 1614, the County of Ravensberg came to the Margraviate of Brandenburg, which became the
Kingdom of Prussia in 1701, and was administered within Minden-Ravensberg from 1719–1807, when it was dissolved during the Napoleonic Wars.
</item 12>

<item 13>
Schermer
Schermer is a former municipality in the Netherlands, in the province of North Holland. The name came from ""skir mere"", which means "bright lake" (ref.
Groenedijk, 2000). Since 2015 it has been a part of Alkmaar.
</item 13>

<item 14>
East Jersey
The Province of East Jersey, along with the Province of West Jersey, between 1674 and 1702 in accordance with the Quintipartite Deed were two distinct political
divisions of the Province of New Jersey, which became the U.S. state of New Jersey. The two provinces were amalgamated in 1702. East Jersey's capital was
located at Perth Amboy. Determination of an exact location for a border between West Jersey and East Jersey was often a matter of dispute.
</item 14>

<item 15>
August Philipp, Duke of Schleswig-Holstein-Sonderburg-Beck
August Philipp, Duke of Schleswig-Holstein-Sonderburg-Beck (11 November 1612 – 6 May 1675) was a Danish-German prince and member of the House of Oldenburg.
After acquiring the estate of Beck in Westfalen in 1646, he took the title of Duke of Schleswig-Holstein-Sonderburg-Beck.
</item 15>

<item 16>
North Holland
The capital and seat of the provincial government is Haarlem, and the province's largest city is the Netherlands' capital Amsterdam. The King's Commissioner of
North Holland is Johan Remkes, serving since 2010. There are 51 municipalities and three (including parts of) water boards in the province.
</item 16>

<item 17>
Hammertown, Ontario
Hammertown is a community located in the township of King, in Ontario, Canada, near the intersection of the 12th concession and 17th sideroad. It was once a
small hamlet which had a general store, blacksmith shop, a schoolhouse, and a post office. People who live in Hammertown provision most of their goods and
services from Nobleton, Bolton or Schomberg.
</item 17>

<item 18>
Andries de Graeff
Free Imperial Knight Andries de Graeff (19 February 1611 – 30 November 1678) was a very powerful member of the Amsterdam branch of the De Graeff - family during
the Dutch Golden Age. He became a mayor of Amsterdam and a powerful Amsterdam regent after the death of his older brother Cornelis de Graeff. Like him and their
father Jacob Dircksz de Graeff he opposed the house of Orange. In the mid-17th century he controlled the finances and politics.
</item 18>

<item 19>
Strasbourg
Strasbourg (/ˈstræzbɜːrɡ/, French pronunciation: ​[stʁaz.buʁ, stʁas.buʁ]; Alsatian: Strossburi; German: Straßburg, [ˈʃtʁaːsbʊɐ̯k]) is the capital and largest
city of the Alsace-Champagne-Ardenne-Lorraine (ACAL) region in eastern France and is the official seat of the European Parliament. Located close to the border
with Germany, it is the capital of the Bas-Rhin département. The city and the region of Alsace were historically predominantly Alemannic-speaking, hence the
city's Germanic name. In 2013, the city proper had 275,718 inhabitants, Eurométropole de Strasbourg (Greater Strasbourg) had 475,934 inhabitants and the
Arrondissement of Strasbourg had 482,384 inhabitants.
</item 19>

<item 20>
New Netherland
who had been dispatched to secure the valley. Many Dutch settlers were sold into slavery in Virginia on Carr's orders, and an entire Mennonite settlement was
wiped out, led by Pieter Corneliszoon Plockhoy near modern Lewes, Delaware. The 1667 Treaty of Breda ended the Second Anglo - Dutch War; the Dutch did not press
their claims on New Netherland, and the status quo was maintained, with the Dutch occupying Suriname and the nutmeg island of Run.
</item 20>
=== END ITEM id=c5f3414f387125f1 ===

=== ITEM id=9f23304fee66b0d6 ===
Gold sentences and facts:
Sentence 0: In 1466, perhaps 40,000 people died of the plague in Paris. During the 16th and 17th centuries, the plague was present in Paris around 30 per cent of the time. The Black Death ravaged Europe for three years before it continued on into Russia, where the disease was present somewhere in the country 25 times between 1350 to 1490. Plague epidemics ravaged London in 1563, 1593, 1603, 1625, 1636, and 1665, reducing its population by 10 to 30% during those years. Over 10% of Amsterdam's population died in 1623–25, and again in 1635–36, 1655, and 1664. Plague occurred in Venice 22 times between 1361 and 1528. The plague of 1576–77 killed 50,000 in Venice, almost a third of the population. Late outbreaks in central Europe included the Italian Plague of 1629–1631, which is associated with troop movements during the Thirty Years' War, and the Great Plague of Vienna in 1679. Over 60% of Norway's population died in 1348–50. The last plague outbreak ravaged Oslo in 1654.
  Fact 0.0: Perhaps 40,000 people died of the plague in Paris in 1466.
  Fact 0.1: During the 16th and 17th centuries, the plague was present in Paris around 30 per cent of the time.
  Fact 0.2: The Black Death ravaged Europe for three years.
  Fact 0.3: The Black Death continued on into Russia after ravaging Europe for three years.
  Fact 0.4: The plague was present somewhere in Russia 25 times between 1350 and 1490.
  Fact 0.5: Plague epidemics ravaged London in 1563, 1593, 1603, 1625, 1636, and 1665.
  Fact 0.6: The plague epidemics reduced London's population by 10 to 30% during those years.
  Fact 0.7: Over 10% of Amsterdam's population died in 1623–25.
  Fact 0.8: Over 10% of Amsterdam's population died again in 1635–36, 1655, and 1664.
  Fact 0.9: Plague occurred in Venice 22 times between 1361 and 1528.
  Fact 0.10: The plague of 1576–77 killed 50,000 people in Venice.
  Fact 0.11: The 50,000 deaths in Venice from the plague of 1576–77 were almost a third of the population.
  Fact 0.12: Late outbreaks in central Europe included the Italian Plague of 1629–1631.
  Fact 0.13: The Italian Plague of 1629–1631 is associated with troop movements during the Thirty Years' War.
  Fact 0.14: Late outbreaks in central Europe included the Great Plague of Vienna in 1679.
  Fact 0.15: Over 60% of Norway's population died in 1348–50.
  Fact 0.16: The last plague outbreak ravaged Oslo in 1654.
Sentence 1: The Martyrdom of Saint Lawrence is a 1558 painting by Titian, now in the church of I Gesuiti in Venice. It so impressed Philip II of Spain that he commissioned a second version in 1567 for the basilica at El Escorial.
  Fact 1.0: The Martyrdom of Saint Lawrence is a 1558 painting by Titian.
  Fact 1.1: The Martyrdom of Saint Lawrence is now in the church of I Gesuiti in Venice.
  Fact 1.2: Philip II of Spain was so impressed by the Martyrdom of Saint Lawrence that he commissioned a second version.
  Fact 1.3: Philip II commissioned the second version in 1567.
  Fact 1.4: The second version was commissioned for the basilica at El Escorial.
Sentence 2: Flora is an oil painting by Italian late Renaissance painter Titian, dated to around 1515 and now held at the Uffizi Gallery in Florence.
  Fact 2.0: Flora is an oil painting by Italian late Renaissance painter Titian.
  Fact 2.1: Flora is dated to around 1515.
  Fact 2.2: Flora is now held at the Uffizi Gallery in Florence.

Retrieved items:
<item 1>
Black Death
In 1466, perhaps 40,000 people died of the plague in Paris. During the 16th and 17th centuries, the plague was present in Paris around 30 per cent of the time.
The Black Death ravaged Europe for three years before it continued on into Russia, where the disease was present somewhere in the country 25 times between 1350
to 1490. Plague epidemics ravaged London in 1563, 1593, 1603, 1625, 1636, and 1665, reducing its population by 10 to 30% during those years. Over 10% of
Amsterdam's population died in 1623–25, and again in 1635–36, 1655, and 1664. Plague occurred in Venice 22 times between 1361 and 1528. The plague of 1576–77
killed 50,000 in Venice, almost a third of the population.
</item 1>

<item 2>
Black Death
Other forms of plague have been implicated by modern scientists. The modern bubonic plague has a mortality rate of 30–75% and symptoms including fever of 38–41
°C (100–106 °F), headaches, painful aching joints, nausea and vomiting, and a general feeling of malaise. Left untreated, of those that contract the bubonic
plague, 80 percent die within eight days. Pneumonic plague has a mortality rate of 90 to 95 percent. Symptoms include fever, cough, and blood-tinged sputum. As
the disease progresses, sputum becomes free flowing and bright red. Septicemic plague is the least common of the three forms, with a mortality rate near 100%.
Symptoms are high fevers and purple skin patches (purpura due to disseminated intravascular coagulation). In cases of pneumonic and particularly septicemic
plague, the progress of the disease is so rapid that there would often be no time for the development of the enlarged lymph nodes that were noted as buboes.
</item 2>

<item 3>
Black Death
Late outbreaks in central Europe included the Italian Plague of 1629–1631, which is associated with troop movements during the Thirty Years' War, and the Great
Plague of Vienna in 1679. Over 60% of Norway's population died in 1348–50. The last plague outbreak ravaged Oslo in 1654.
</item 3>

<item 4>
Black Death
The Black Death, also known as the Great Plague, the Black Plague, or the Plague, was one of the most devastating pandemics in human history, resulting in the
deaths of an estimated 75 to 200 million people in Eurasia and peaking in Europe from 1347 to 1351. The bacterium Yersinia pestis, which results in several
forms of plague, is believed to have been the cause. The plague created a series of religious, social and economic upheavals, which had profound effects on the
course of European history.
</item 4>

<item 5>
Black Death
In 1348, the plague spread so rapidly that before any physicians or government authorities had time to reflect upon its origins, about a third of the European
population had already perished. In crowded cities, it was not uncommon for as much as 50% of the population to die. The disease bypassed some areas, and the
most isolated areas were less vulnerable to contagion. Monks and priests were especially hard hit since they cared for victims of the Black Death.
</item 5>

<item 6>
Black Death
The Black Death is thought to have originated in the arid plains of Central Asia, where it then travelled along the Silk Road, reaching Crimea by 1343. From
there, it was most likely carried by Oriental rat fleas living on the black rats that were regular passengers on merchant ships. Spreading throughout the
Mediterranean and Europe, the Black Death is estimated to have killed 30 -- 60% of Europe's total population. In total, the plague may have reduced the world
population from an estimated 450 million down to 350 -- 375 million in the 14th century. The world population as a whole did not recover to pre-plague levels
until the 17th century. The plague recurred occasionally in Europe until the 19th century.
</item 6>

<item 7>
Clara Peeters
Clara Peeters (fl. 1607–1621) was a still-life painter who came from Antwerp and trained in the tradition of Flemish Baroque painting, but probably made her
career mostly in the new Dutch Republic, as part of Dutch Golden Age painting. Many aspects of her life and work remain very unclear, especially outside the
period 1607 to 1621 from which period dated paintings are known. As Seymour Slive puts it "Not a single uncontested document has surfaced about her life but
there is reason to believe she was active in both Flanders and Holland."
</item 7>

<item 8>
Black Death
The Black Death, also known as the Great Plague, the Black Plague, or simply the Plague, was one of the most devastating pandemics in human history, resulting
in the deaths of an estimated 75 to 200 million people in Eurasia and peaking in Europe from 1347 to 1351. The bacterium Yersinia pestis, which results in
several forms of plague, is believed to have been the cause. The plague created a series of religious, social and economic upheavals, which had profound effects
on the course of European history.
</item 8>

<item 9>
Black Death
The most widely accepted estimate for the Middle East, including Iraq, Iran and Syria, during this time, is for a death rate of about a third. The Black Death
killed about 40% of Egypt's population. Half of Paris's population of 100,000 people died. In Italy, the population of Florence was reduced from 110–120
thousand inhabitants in 1338 down to 50 thousand in 1351. At least 60% of the population of Hamburg and Bremen perished, and a similar percentage of Londoners
may have died from the disease as well. Interestingly while contemporary reports account of mass burial pits being created in response to the large numbers of
dead, recent scientific investigations of a burial pit in Central London found well-preserved individuals to be buried in isolated, evenly spaced graves,
suggesting at least some pre-planning and Christian burials at this time. Before 1350, there were about 170,000 settlements in Germany, and this was reduced by
nearly 40,000 by 1450.
</item 9>

<item 10>
Black Death
Medical knowledge had stagnated during the Middle Ages. The most authoritative account at the time came from the medical faculty in Paris in a report to the
king of France that blamed the heavens, in the form of a conjunction of three planets in 1345 that caused a "great pestilence in the air". This report became
the first and most widely circulated of a series of plague tracts that sought to give advice to sufferers. That the plague was caused by bad air became the most
widely accepted theory. Today, this is known as the Miasma theory. The word 'plague' had no special significance at this time, and only the recurrence of
outbreaks during the Middle Ages gave it the name that has become the medical term.
</item 10>

<item 11>
Black Death
In addition to arguing that the rat population was insufficient to account for a bubonic plague pandemic, sceptics of the bubonic plague theory point out that
the symptoms of the Black Death are not unique (and arguably in some accounts may differ from bubonic plague); that transference via fleas in goods was likely
to be of marginal significance; and that the DNA results may be flawed and might not have been repeated elsewhere, despite extensive samples from other mass
graves. Other arguments include the lack of accounts of the death of rats before outbreaks of plague between the 14th and 17th centuries; temperatures that are
too cold in northern Europe for the survival of fleas; that, despite primitive transport systems, the spread of the Black Death was much faster than that of
modern bubonic plague; that mortality rates of the Black Death appear to be very high; that, while modern bubonic plague is largely endemic as a rural disease,
the Black Death indiscriminately struck urban and rural areas; and that the pattern of the Black Death, with major outbreaks in the same areas separated by 5 to
15 years, differs from modern bubonic plague—which often becomes endemic for decades with annual flare-ups.
</item 11>

<item 12>
Black Death
The plague disease, caused by Yersinia pestis, is enzootic (commonly present) in populations of fleas carried by ground rodents, including marmots, in various
areas including Central Asia, Kurdistan, Western Asia, Northern India and Uganda. Due to climate change in Asia, rodents began to flee the dried out grasslands
to more populated areas, spreading the disease. Nestorian graves dating to 1338 -- 1339 near Lake Issyk Kul in Kyrgyzstan have inscriptions referring to plague
and are thought by many epidemiologists to mark the outbreak of the epidemic, from which it could easily have spread to China and India. In October 2010,
medical geneticists suggested that all three of the great waves of the plague originated in China. In China, the 13th - century Mongol conquest caused a decline
in farming and trading. However, economic recovery had been observed at the beginning of the 14th century. In the 1330s, a large number of natural disasters and
plagues led to widespread famine, starting in 1331, with a deadly plague arriving soon after.
</item 12>

<item 13>
Black Death
The Black Death ravaged much of the Islamic world. Plague was present in at least one location in the Islamic world virtually every year between 1500 and 1850.
Plague repeatedly struck the cities of North Africa. Algiers lost 30 to 50 thousand inhabitants to it in 1620–21, and again in 1654–57, 1665, 1691, and 1740–42.
Plague remained a major event in Ottoman society until the second quarter of the 19th century. Between 1701 and 1750, thirty-seven larger and smaller epidemics
were recorded in Constantinople, and an additional thirty-one between 1751 and 1800. Baghdad has suffered severely from visitations of the plague, and sometimes
two-thirds of its population has been wiped out.
</item 13>

<item 14>
Black Death
It is recognised that an epidemiological account of the plague is as important as an identification of symptoms, but researchers are hampered by the lack of
reliable statistics from this period. Most work has been done on the spread of the plague in England, and even estimates of overall population at the start vary
by over 100% as no census was undertaken between the time of publication of the Domesday Book and the year 1377. Estimates of plague victims are usually
extrapolated from figures from the clergy.
</item 14>

<item 15>
Black Death
The plague theory was first significantly challenged by the work of British bacteriologist J. F. D. Shrewsbury in 1970, who noted that the reported rates of
mortality in rural areas during the 14th-century pandemic were inconsistent with the modern bubonic plague, leading him to conclude that contemporary accounts
were exaggerations. In 1984 zoologist Graham Twigg produced the first major work to challenge the bubonic plague theory directly, and his doubts about the
identity of the Black Death have been taken up by a number of authors, including Samuel K. Cohn, Jr. (2002), David Herlihy (1997), and Susan Scott and
Christopher Duncan (2001).
</item 15>

<item 16>
Black Death
Epidemics that may have included plague killed an estimated 25 million Chinese and other Asians during the 15 years before it reached Constantinople in 1347.
</item 16>

<item 17>
Black Death
The historian Francis Aidan Gasquet wrote about the 'Great Pestilence' in 1893 and suggested that "it would appear to be some form of the ordinary Eastern or
bubonic plague". He was able to adopt the epidemiology of the bubonic plague for the Black Death for the second edition in 1908, implicating rats and fleas in
the process, and his interpretation was widely accepted for other ancient and medieval epidemics, such as the Justinian plague that was prevalent in the Eastern
Roman Empire from 541 to 700 CE.
</item 17>

<item 18>
Consequences of the Black Death
Consequences of the Black Death included a series of religious, social, and economic upheavals, which had profound effects on the course of European history.
The Black Death was one of the most devastating pandemics in human history, peaking in Europe between 1347 and 1350 with 30% to 65% of the population killed. It
reduced world population from an estimated 450 million to between 350 and 375 million. It took 80 and in some areas more than 150 years for Europe's population
to recover.
</item 18>

<item 19>
Valencia
The city went through serious troubles in the mid-fourteenth century. On the one hand were the decimation of the population by the Black Death of 1348 and
subsequent years of epidemics — and on the other, the series of wars and riots that followed. Among these were the War of the Union, a citizen revolt against
the excesses of the monarchy, led by Valencia as the capital of the kingdom — and the war with Castile, which forced the hurried raising of a new wall to resist
Castilian attacks in 1363 and 1364. In these years the coexistence of the three communities that occupied the city—Christian, Jewish and Muslim — was quite
contentious. The Jews who occupied the area around the waterfront had progressed economically and socially, and their quarter gradually expanded its boundaries
at the expense of neighbouring parishes. Meanwhile, Muslims who remained in the city after the conquest were entrenched in a Moorish neighbourhood next to the
present-day market Mosen Sorel. In 1391 an uncontrolled mob attacked the Jewish quarter, causing its virtual disappearance and leading to the forced conversion
of its surviving members to Christianity. The Muslim quarter was attacked during a similar tumult among the populace in 1456, but the consequences were minor.
</item 19>

<item 20>
Flora (Titian)
Flora is an oil painting by Italian late Renaissance painter Titian, dated to around 1515 and now held at the Uffizi Gallery in Florence.
</item 20>
=== END ITEM id=9f23304fee66b0d6 ===
