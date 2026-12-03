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

=== ITEM id=98affc314b7d8f2a ===
Gold sentences and facts:
Sentence 0: Arna Selznick is a Canadian director and artist, known for directing Nelvana's 1985 animated film "The Care Bears Movie". Arna owns and operates a studio called Dancingmonkeys with her husband/partner John van Bruggen.
  Fact 0.0: Arna Selznick is a Canadian director and artist.
  Fact 0.1: Arna Selznick is known for directing Nelvana's 1985 animated film 'The Care Bears Movie'.
  Fact 0.2: Arna Selznick owns and operates a studio called Dancingmonkeys.
  Fact 0.3: Arna Selznick operates Dancingmonkeys with her husband/partner John van Bruggen.
Sentence 1: The Toronto Coach Terminal is the central bus station for inter-city services in Toronto, Ontario, Canada. It is located at 610 Bay Street, in the city's Downtown. The terminal is owned by Toronto Coach Terminal Inc., a wholly owned subsidiary of the Toronto Transit Commission (TTC). The TTC managed the station directly until July 8, 2012, when it was leased out in its entirety to bus lines Coach Canada and Greyhound Canada for $1.2 million annually. Opened in 1931 as the Gray Coach Terminal, the Art Deco style terminal was home base for Gray Coach, an interurban bus service then owned by the TTC. It replaced an earlier open air terminal, Gray Line Terminal.
  Fact 1.0: The Toronto Coach Terminal is the central bus station for inter-city services in Toronto, Ontario, Canada.
  Fact 1.1: The Toronto Coach Terminal is located at 610 Bay Street, in the city's Downtown.
  Fact 1.2: The Toronto Coach Terminal is owned by Toronto Coach Terminal Inc.
  Fact 1.3: Toronto Coach Terminal Inc. is a wholly owned subsidiary of the Toronto Transit Commission (TTC).
  Fact 1.4: The TTC managed the station directly until July 8, 2012.
  Fact 1.5: On July 8, 2012, the station was leased out in its entirety to bus lines Coach Canada and Greyhound Canada for $1.2 million annually.
  Fact 1.6: The Toronto Coach Terminal opened in 1931 as the Gray Coach Terminal.
  Fact 1.7: The Gray Coach Terminal is an Art Deco style terminal.
  Fact 1.8: The Gray Coach Terminal was home base for Gray Coach, an interurban bus service then owned by the TTC.
  Fact 1.9: The Gray Coach Terminal replaced an earlier open air terminal, Gray Line Terminal.
Sentence 2: Turner is currently a professor for the Classical Animation program at Sheridan College in Oakville. Previously she taught for Max the Mutt Animation School in Toronto. She will teach the fifth year of the Animex (Animation Exploration) workshop at Visual Arts Brampton Creative Studio.
  Fact 2.0: Turner is currently a professor for the Classical Animation program at Sheridan College in Oakville.
  Fact 2.1: Turner previously taught for Max the Mutt Animation School in Toronto.
  Fact 2.2: Turner will teach the fifth year of the Animex (Animation Exploration) workshop at Visual Arts Brampton Creative Studio.

Retrieved items:
<item 1>
General Electric
GE is a multinational conglomerate headquartered in Fairfield, Connecticut. Its main offices are located at 30 Rockefeller Plaza at Rockefeller Center in New
York City, known now as the Comcast Building. It was formerly known as the GE Building for the prominent GE logo on the roof; NBC's headquarters and main
studios are also located in the building. Through its RCA subsidiary, it has been associated with the center since its construction in the 1930s. GE moved its
corporate headquarters from the GE Building on Lexington Avenue to Fairfield in 1974.
</item 1>

<item 2>
José Antunes Sobrinho
In the original city plan, the interstate buses should also stop at the Central Station. Because of the growth of Brasília (and corresponding growth in the bus
fleet), today the interstate buses leave from the older interstate station (called Rodoferroviária), located at the western end of the Eixo Monumental. The
Central Bus Station also contains a main metro station. A new bus station was opened in July 2010. It is on Saída Sul (South Exit) near Parkshopping Mall and
with its metro station, and it's also an inter-state bus station, used only to leave the Federal District.
</item 2>

<item 3>
Hyundai Aero City
The Hyundai Aero City (hangul:현대 에어로시티) is a heavy-duty single-decker bus built by Hyundai Motor Company and primarily used as a city bus and a intercity bus as
either a complete bus or a bus chassis. It is distinguishable by a front 'Aero City' badge, but the common Hyundai badge is usually on the rear. The model's
principal competitors is the Daewoo BS/BM bus series, but it also competed against the now-discontinued Kia AM bus series (originally Asia AM).
</item 3>

<item 4>
Toronto Coach Terminal
The Toronto Coach Terminal is the central bus station for inter-city services in Toronto, Ontario, Canada. It is located at 610 Bay Street, in the city's
Downtown. The terminal is owned by Toronto Coach Terminal Inc., a wholly owned subsidiary of the Toronto Transit Commission (TTC). The TTC managed the station
directly until July 8, 2012, when it was leased out in its entirety to bus lines Coach Canada and Greyhound Canada for $1.2 million annually. Opened in 1931 as
the Gray Coach Terminal, the Art Deco style terminal was home base for Gray Coach, an interurban bus service then owned by the TTC. It replaced an earlier open
air terminal, Gray Line Terminal.
</item 4>

<item 5>
Montclair-Boonton Line
Trains along the Montclair-Boonton Line heading eastward usually originate at Hackettstown, Mount Olive, Lake Hopatcong, Dover, or Montclair State University,
bound for either Hoboken Terminal or New York Penn Station.
</item 5>

<item 6>
Alvarado Transportation Center
The Alvarado Transportation Center (ATC) is a multimodal transit hub located at 100 1st Street SW in Downtown Albuquerque, New Mexico. The complex was built as
a hub for Albuquerque's regional transit system and as a replacement for Albuquerque's previous bus depot and train station. The center serves ABQ RIDE, Amtrak,
Greyhound Lines, and the New Mexico Rail Runner Express commuter rail line.
</item 6>

<item 7>
Studio 60 on the Sunset Strip
The series takes place behind the scenes of a live sketch comedy show (also called "Studio 60 on the Sunset Strip" or "Studio 60") on the fictional television
network NBS (National Broadcasting System), whose format is similar to that of NBC's "Saturday Night Live". National Broadcasting System is owned by the TMG
Corporation. The show-within-a-show is run by executive producers Matt Albie (Matthew Perry) and Danny Tripp (Bradley Whitford). Matt serves as the head writer
and Danny produces the show.
</item 7>

<item 8>
Gilbert House (Worthington, Ohio)
The Gilbert House is a small historic residence in the city of Worthington, Ohio, United States. Constructed in the 1820s and later moved to the present
location, it has been named a historic site.
</item 8>

<item 9>
Billy Goat Tavern
The first location, at 1855 W. Madison St., was opened in 1934 when William ``Billy Goat ''Sianis bought the Lincoln Tavern, near Chicago Stadium, for $205 with
a bounced check (he made good on it with the proceeds from the first weekend they were open). When the 1944 Republican National Convention came to town, he
posted a sign saying`` No Republicans allowed,'' causing the place to be packed with Republicans demanding to be served. Of course, a great deal of publicity
followed, which Sianis characteristically took advantage of.
</item 9>

<item 10>
Bussen Trafikkselskap
Bussen Trafikkselskap was a Norwegian bus company that operated the "yellow" city bus in Kristiansand and surrounding areas Vennesla, Søgne and Songdalen. The
company had about 300 employees and operates on contract with Vest-Agder Kollektivtrafikk. Nettbuss Sør (blue buses) took over the local buses in Kristiansand
01.01.2011.
</item 10>

<item 11>
Hyundai Global 900
The Hyundai Global 900 (hangul:현대 글로벌900) is a heavy-duty bus built by Hyundai Motor Company. It was primarily available as short-body city bus and tourist
buses.
</item 11>

<item 12>
PD-4501 Scenicruiser
The GMC PD-4501 Scenicruiser, manufactured by General Motors for The Greyhound Corporation, was a three-axle monocoque two-level coach used by Greyhound from
July 1954 into the mid-70's. 1,001 were made between 1954 and 1956.
</item 12>

<item 13>
Montevideo
The State Railways Administration of Uruguay (AFE) operates three commuter rail lines, namely the Empalme Olmos, San Jose and Florida. These lines operate to
major suburban areas of Canelones, San José and Florida. Within the Montevideo city limits, local trains stop at Lorenzo Carnelli, Yatai (Step Mill), Sayago,
Columbus (line to San Jose and Florida), Peñarol and Manga (line Empalme Olmos) stations. The historic 19th century General Artigas Central Station located in
the neighbourhood of Aguada, six blocks from the central business district, was abandoned 1 March 2003 and remains closed. A new station, 500 metres (1,600 ft)
north of the old one and part of the Tower of Communications modern complex, has taken over the rail traffic.
</item 13>

<item 14>
New York City
New York City's public bus fleet is the largest in North America, and the Port Authority Bus Terminal, the main intercity bus terminal of the city, serves 7,000
buses and 200,000 commuters daily, making it the busiest bus station in the world.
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
Dell
Dell previously had its headquarters in the Arboretum complex in northern Austin, Texas. In 1989 Dell occupied 127,000 square feet (11,800 m2) in the Arboretum
complex. In 1990, Dell had 1,200 employees in its headquarters. In 1993, Dell submitted a document to Round Rock officials, titled "Dell Computer Corporate
Headquarters, Round Rock, Texas, May 1993 Schematic Design." Despite the filing, during that year the company said that it was not going to move its
headquarters. In 1994, Dell announced that it was moving most of its employees out of the Arboretum, but that it was going to continue to occupy the top floor
of the Arboretum and that the company's official headquarters address would continue to be the Arboretum. The top floor continued to hold Dell's board room,
demonstration center, and visitor meeting room. Less than one month prior to August 29, 1994, Dell moved 1,100 customer support and telephone sales employees to
Round Rock. Dell's lease in the Arboretum had been scheduled to expire in 1994.
</item 16>

<item 17>
Addison Transit Center
Addison Transit Center is a bus-only station located along Quorum Drive and Addison Road in Addison, Texas (USA). The station opened in 1999. This transit
center will become a future rail station on the Silver Line as part of DART's 2030 Transit System Plan.
</item 17>

<item 18>
Atlantic City, New Jersey
By 1878, because of the growing popularity of the city, one railroad line could no longer keep up with demand. Soon, the Philadelphia and Atlantic City Railway
was also constructed to transport tourists to Atlantic City. At this point massive hotels like The United States and Surf House, as well as smaller rooming
houses, had sprung up all over town. The United States Hotel took up a full city block between Atlantic, Pacific, Delaware, and Maryland Avenues. These hotels
were not only impressive in size, but featured the most updated amenities, and were considered quite luxurious for their time.
</item 18>

<item 19>
Stansted Transit
Stansted Transit Buses Ltd was a bus operating company based in Braintree, with an outstation at Saffron Walden, United Kingdom.
</item 19>

<item 20>
Loew's Grand Theatre
Loew's Grand Theater, originally DeGive's Grand Opera House, was a movie theater at the corner of Peachtree and Forsyth Streets in downtown Atlanta, Georgia, in
the United States. It was most famous as the site of the 1939 premiere of "Gone with the Wind", which was attended by the stars of the film, except for the
African Americans who appeared in it, who were also excluded from the souvenir program. (They were to be segregated and be in the "colored-only" regions if they
were to be present in the theaters at all.)
</item 20>
=== END ITEM id=98affc314b7d8f2a ===
