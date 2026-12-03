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

=== ITEM id=6008869e151235c7 ===
Gold sentences and facts:
Sentence 0: Sony Music Entertainment Inc. (sometimes known as Sony Music or by the initials, SME) is an American music corporation managed and operated by Sony Corporation of America (SCA), a subsidiary of Japanese conglomerate Sony Corporation. In 1929, the enterprise was first founded as American Record Corporation (ARC) and, in 1938, was renamed Columbia Recording Corporation, following ARC's acquisition by CBS. In 1966, the company was reorganized to become CBS Records. In 1987, Sony Corporation of Japan bought the company, and in 1991, renamed it SME. It is the world's second largest recorded music company, after Universal Music Group.
  Fact 0.0: Sony Music Entertainment Inc. is sometimes known as Sony Music or by the initials SME.
  Fact 0.1: Sony Music Entertainment Inc. is an American music corporation.
  Fact 0.2: Sony Music Entertainment Inc. is managed and operated by Sony Corporation of America (SCA).
  Fact 0.3: Sony Corporation of America is a subsidiary of Japanese conglomerate Sony Corporation.
  Fact 0.4: In 1929, Sony Music Entertainment was first founded as American Record Corporation (ARC).
  Fact 0.5: In 1938, American Record Corporation was renamed Columbia Recording Corporation.
  Fact 0.6: The 1938 renaming followed ARC's acquisition by CBS.
  Fact 0.7: In 1966, the company was reorganized to become CBS Records.
  Fact 0.8: In 1987, Sony Corporation of Japan bought the company.
  Fact 0.9: In 1991, Sony Corporation of Japan renamed the company SME.
  Fact 0.10: SME is the world's second largest recorded music company, after Universal Music Group.
Sentence 1: Långa nätter is the debut album by singer-songwriter Melissa Horn, released April 30, 2008, on Sony Music Entertainment. It was produced by Lasse Englund and Jan Radesjö. The album features the singles "Långa nätter", "En famn för mig" and "Som jag hade dig förut", a duet with Lars Winnerbäck.
  Fact 1.0: Långa nätter is the debut album by singer-songwriter Melissa Horn.
  Fact 1.1: Långa nätter was released on April 30, 2008.
  Fact 1.2: Långa nätter was released on Sony Music Entertainment.
  Fact 1.3: Långa nätter was produced by Lasse Englund and Jan Radesjö.
  Fact 1.4: The album Långa nätter features the singles 'Långa nätter', 'En famn för mig' and 'Som jag hade dig förut'.
  Fact 1.5: The single 'Som jag hade dig förut' is a duet with Lars Winnerbäck.
Sentence 2: The Right Stuff Records is a reissue record label that was part of EMI, which is now owned by Universal Music Group and is based out of Santa Monica, California.
  Fact 2.0: The Right Stuff Records is a reissue record label.
  Fact 2.1: The Right Stuff Records was part of EMI.
  Fact 2.2: EMI is now owned by Universal Music Group.
  Fact 2.3: The Right Stuff Records is based out of Santa Monica, California.
Sentence 3: Santa Monica has a bike action plan and recently launched a Bicycle sharing system in November 2015. The city is traversed by the Marvin Braude Bike Trail. Santa Monica has received the Bicycle Friendly Community Award (Bronze in 2009, Silver in 2013) by the League of American Bicyclists. Local bicycle advocacy organizations include Santa Monica Spoke, a local chapter of the Los Angeles County Bicycle Coalition. Santa Monica is thought to be one of the leaders for bicycle infrastructure and programming in Los Angeles County.[citation needed]
  Fact 3.0: Santa Monica has a bike action plan.
  Fact 3.1: Santa Monica launched a bicycle sharing system in November 2015.
  Fact 3.2: The Marvin Braude Bike Trail traverses Santa Monica.
  Fact 3.3: Santa Monica received the Bicycle Friendly Community Award (Bronze in 2009, Silver in 2013) from the League of American Bicyclists.
  Fact 3.4: Local bicycle advocacy organizations include Santa Monica Spoke.
  Fact 3.5: Santa Monica Spoke is a local chapter of the Los Angeles County Bicycle Coalition.
  Fact 3.6: Santa Monica is thought to be one of the leaders for bicycle infrastructure and programming in Los Angeles County.

Retrieved items:
<item 1>
Melbourne
The city previously held the nation's premier long distance swimming event the annual Race to Prince's Bridge, in the Yarra River.
</item 1>

<item 2>
Kallhälls BK
Kallhälls BK was a sports club in Bosön, Sweden. The club won the Swedish men's national volleyball championship in 1964.
</item 2>

<item 3>
Voices of Wonder
Voices of Wonder aka Voice of Wonder Records was one of the most important rock record labels in Oslo, Norway in the early 1990s. The label was fronted by a
small and intimate record store on Olaf Ryes plass, which in addition to the labels own artists specialized in the English Earache Records and the American Sub
Pop labels.
</item 3>

<item 4>
Storvreta IBK
The Storvreta Innebandyklubb or Storvreta IBK, is a floorball club based in Storvreta, Sweden. The men's team plays in Sweden's highest floorball league, the
SSL. They won the Swedish national championship in 2010, 2011, 2012, 2016, 2018 and 2019.
</item 4>

<item 5>
Seattle
Prior to moving its headquarters to Chicago, aerospace manufacturer Boeing (#30) was the largest company based in Seattle. Its largest division is still
headquartered in nearby Renton, and the company has large aircraft manufacturing plants in Everett and Renton, so it remains the largest private employer in the
Seattle metropolitan area. Former Seattle Mayor Greg Nickels announced a desire to spark a new economic boom driven by the biotechnology industry in 2006. Major
redevelopment of the South Lake Union neighborhood is underway, in an effort to attract new and established biotech companies to the city, joining biotech
companies Corixa (acquired by GlaxoSmithKline), Immunex (now part of Amgen), Trubion, and ZymoGenetics. Vulcan Inc., the holding company of billionaire Paul
Allen, is behind most of the development projects in the region. While some see the new development as an economic boon, others have criticized Nickels and the
Seattle City Council for pandering to Allen's interests at taxpayers' expense. Also in 2006, Expansion Magazine ranked Seattle among the top 10 metropolitan
areas in the nation for climates favorable to business expansion.
</item 5>

<item 6>
Country Music Association Award for Entertainer of the Year
Country Music Association Award for Entertainer of the Year Country United States Presented by Country Music Association First awarded 1967 Currently held by
Garth Brooks (2017)
</item 6>

<item 7>
Katrineholm
Katrineholm ( ) is a locality and the seat of Katrineholm Municipality, Södermanland County, Sweden with 21,993 inhabitants in 2010. It is located in the inland
of Södermanland and is the third largest urban area in the county after Eskilstuna and county seat Nyköping.
</item 7>

<item 8>
New York City
In its 2013 ParkScore ranking, The Trust for Public Land reported that the park system in New York City was the second best park system among the 50 most
populous U.S. cities, behind the park system of Minneapolis. ParkScore ranks urban park systems by a formula that analyzes median park size, park acres as
percent of city area, the percent of city residents within a half-mile of a park, spending of park services per resident, and the number of playgrounds per
10,000 residents.
</item 8>

<item 9>
Nobel Prize in Literature
The Nobel Prize in Literature (Swedish: Nobelpriset i litteratur) is a Swedish literature prize that is awarded annually, since 1901, to an author from any
country who has, in the words of the will of Swedish industrialist Alfred Nobel, produced ``in the field of literature the most outstanding work in an ideal
direction ''(original Swedish:`` den som inom litteraturen har producerat det mest framstående verket i en idealisk riktning''). Though individual works are
sometimes cited as being particularly noteworthy, the award is based on an author's body of work as a whole. The Swedish Academy decides who, if anyone, will
receive the prize. The academy announces the name of the laureate in early October. It is one of the five Nobel Prizes established by the will of Alfred Nobel
in 1895. It will not be awarded in 2018, but two names will be awarded in 2019.
</item 9>

<item 10>
Vancouver Community Library
The Vancouver Community Library is a library in Vancouver, Washington, in the United States. Part of the Fort Vancouver Regional Library District, the
83,000-square-foot library is the second largest in the Portland metropolitan area, second to the Central Library in Portland, Oregon. The library's grand
opening was held on July 17, 2011. It is a LEED Gold Certified building.
</item 10>

<item 11>
Lisberg
Lisberg is a community in Bavaria, Germany. It is in the Upper Franconian district of Bamberg and a member of the administrative community
("Verwaltungsgemeinschaft") of Lisberg, lying in the Steigerwald (forest).
</item 11>

<item 12>
Lisa Ekdahl (album)
Lisa Ekdahl is a 1994 Lisa Ekdahl studio album. For the album, she was awarded a Grammis Award in the "album of the year" category.
</item 12>

<item 13>
Metropolis International
Metropolis International Group Limited, established in 1994, is a predominantly UK-based media and technology group specialising in business, consumer and
travel media including awards, events and websites, business software, and reward and benefit programmes. It currently has 300 employees and runs offices in
West London, Croydon, Bolton, Chester, Dublin, Acton and New York City. The company's headquarters are currently located in Acton, West London.
</item 13>

<item 14>
Stockholm Mean Machines
Stockholm Mean Machines is the oldest and most successful football club in Sweden. The club was established in 1972, the same year the sport was introduced in
the country. They started playing in the Stockholm suburb of Danderyd. The ambition of the Stockholm Mean Machines has always been to be the premier team in
Sweden and in Europe, the men's team leads the nation in seasons played in the premier league in Sweden (Superserien) and its 11 national championships is also
most of any team. The ladies team is the reigning national champions. The club is also represented in all youth leagues (U11, U13, U15, U17 and U19).
</item 14>

<item 15>
Bozeman, Montana
Bozeman is a city in and the seat of Gallatin County, Montana, United States. Located in southwest Montana, the 2010 census put Bozeman's population at 37,280
and by 2016 the population rose to 45,250, making it the fourth largest city in Montana. It is the principal city of the Bozeman, MT Micropolitan Statistical
Area, consisting of all of Gallatin County with a population of 97,304. It is the largest Micropolitan Statistical Area in Montana and is the third largest of
all of Montana's statistical areas.The city is named after John M. Bozeman who established the Bozeman Trail and was a founder of the town in August 1864. The
town became incorporated in April 1883 with a city council form of government and in January 1922 transitioned to its current city manager/city commission form
of government. Bozeman was elected an All-America City in 2001 by the National Civic League.Bozeman is home to Montana State University. The local newspaper is
the Bozeman Daily Chronicle, and the city is served by Bozeman Yellowstone International Airport.
</item 15>

<item 16>
Rebelle Records
Rebelle Records AB is a record label founded by Björn Afzelius in 1988. The name is a convergence of his two daughters' names "Rebecca" and "Isabelle". The
company, which holds the rights to all of Afzelius music is now located in Snekkersten, Denmark.
</item 16>

<item 17>
Åsane (municipality)
Åsane is a former municipality in Hordaland county, Norway. The municipality existed from 1904 until 1972. The municipality encompassed the northern part of the
Bergen Peninsula, roughly corresponding to the present-day borough of Åsane in the city-municipality of Bergen. The administrative centre of the municipality
was the village of Eidsvåg. The main church for the municipality was Åsane Church. Historically, the area was called "Aasene", but with spelling reforms in the
Norwegian language, the modern spelling has been "Åsane" since about 1920.
</item 17>

<item 18>
2008 European Road Championships
The 2008 European Road Championships were held in Stresa, Pettenasco, Arona and Verbania, in the province of Novare and Verbano-Cusio-Ossola, Italy, between
July 3 and July 6, 2008. Regulated by the European Cycling Union. The event consisted of a road race and a time trial for men and women under 23 and juniors.
</item 18>

<item 19>
Balestrand
The mayor "(ordførar)" of a municipality in Norway is a representative of the majority party of the municipal council who is elected to lead the council. Harald
Offerdal of the Labour Party was elected mayor of Balestrand for the 2011–2015 term and re-elected to the 2015-2019 term.
</item 19>

<item 20>
Mill City, Butte County, California
Mill City is a former settlement in Butte County, California, United States. It was located adjacent to and shared a post office with Magalia (then, Dogtown).
</item 20>

<item 21>
Lateduster
Lateduster is an American instrumental music group from Minneapolis, Minnesota. It was most active between 1999 and 2003, with reunion shows in 2005 and 2011.
The band's core members were Andrew Broder, Martin Dosh, JG Everest and Bryan Olson.
</item 21>

<item 22>
Eidsvåg Church
Eidsvåg Church () is a parish church in Bergen municipality in Hordaland county, Norway. It is located in the Eidsvåg neighborhood in the city of Bergen. The
church is part of the Eidsvåg parish in the Arna og Åsane deanery in the Diocese of Bjørgvin. The large, white, concrete church was built in 1981 by the
architectural firm "Lund + Slaatto Arkitekter". The church is a large cube shape, and it seats 300 people, and the main sanctuary is expandable up to 550
people.
</item 22>

<item 23>
Mälartorget
Mälartorget () is a public square in Gamla stan, the old town in central Stockholm, Sweden, named after its location on the western waterfront of the old town
facing Lake Mälaren. Connected to the square are the streets and alleys Munkbrogatan, Schönfeldts Gränd, Tyska Brinken, and Lejonstedts Gränd, while the traffic
route Munkbroleden separates its from the quay. The main exit of the Gamla stan metro station is located on Mälartorget.
</item 23>

<item 24>
Nobel Prize in Literature
The Nobel Prize in Literature (Swedish: Nobelpriset i litteratur) has been awarded annually, since 1901, to an author from any country who has, in the words of
the will of Alfred Nobel, produced ``in the field of literature the most outstanding work in an ideal direction ''(original Swedish: den som inom litteraturen
har producerat det mest framstående verket i en idealisk riktning). Though individual works are sometimes cited as being particularly noteworthy, here`` work''
refers to an author's work as a whole. The Swedish Academy decides who, if anyone, will receive the prize in any given year. The academy announces the name of
the chosen laureate in early October. It is one of the five Nobel Prizes established by the will of Alfred Nobel in 1895; the others are the Nobel Prize in
Chemistry, Nobel Prize in Physics, Nobel Peace Prize, and Nobel Prize in Physiology or Medicine.
</item 24>

<item 25>
Cannondale Bicycle Corporation
The Cannondale Bicycle Corporation is an American division of Canadian conglomerate Dorel Industries that supplies bicycles. It is headquartered in Wilton,
Connecticut with manufacturing and assembly facilities in China.
</item 25>

<item 26>
Sleaszy Rider Records
Sleaszy Rider Records is an independent record label which was founded in 1999 by Tolis G. Palantzas. The head office of the label is located in Greece. The
label is mainly distributed in Europe by Sony Music/EMI. The label also distributes releases in Greece from numerous labels, including Roadrunner Records, SPV,
and Pagan Records.
</item 26>

<item 27>
Närke and Värmland County
Närke and Värmland County () was the earlier name of Örebro County in Sweden, between 1634 and 1779. In that year Värmland ceded to form Värmland County. Since
Närke only corresponded the southern part of the remaining territory and the name was changed to reflect the city where the Governor resided, namely Örebro.
</item 27>

<item 28>
Kanthaugen Freestyle Arena
Venue planning started after Lillehammer was awarded the Olympics in 1988. In the bid, Kanthaugen had been envisaged as the site of the sliding center. In 1989,
the Lillehammer Olympic Organizing Committee (LOOC) proposed that the ski jumping hill and ski stadium instead be located there. Placing venues at Kanthaugen
was controversial, as it would result in permanent encroachments in the one of the town's main recreational areas. Ultimately, only the freestyle arena and ski
jump were placed at Kanthaugen, with the ski stadium placed further away from town. Kanthaugen Freestyle Arena was along with Lysgårdsbakken designed by Økaw
Arkitekter. The area development plan was passed in August 1991. The responsibility for construction originally rested on Lillehammer Municipality, but LOOC
took over responsibility in November 1991. The decision to include aerials in the Olympic program was made in October 1992.
</item 28>

<item 29>
Store Lungegårdsvannet
Store Lungegårdsvannet is a bay located in the city and municipality of Bergen in Hordaland county, Norway. The bay separates the city centre, located in the
borough of Bergenhus, from the southern boroughs of the city, Årstad, Fana, and Ytrebygda. The bay is situated at the end of the Puddefjorden.
</item 29>

<item 30>
Bike, Ethiopia
Bike () is a town in central Ethiopia of the Somali Region in the Shinile Zone. It is located 72 km west of Shinile. The town is located on the main railway
between Djibouti City and Addis Ababa.
</item 30>

<item 31>
Gothenburg Cathedral
Gothenburg Cathedral () is a cathedral in Gothenburg, the second largest city in Sweden. It is the seat of the bishop of the diocese of Gothenburg in the Church
of Sweden.
</item 31>

<item 32>
2007 UCI Road World Championships
The 2007 UCI Road World Championships took place in Stuttgart, Germany, between September 25 and September 30, 2007. The event consisted of a road race and a
time trial for men, women and men under 23. Italian Paolo Bettini and Swiss Fabian Cancellara both won their second world championships in a row in the elite
men's road race and time trial respectively.
</item 32>

<item 33>
Los Alamos, California
Los Alamos (Spanish for "The Cottonwoods") is a census-designated place (CDP) in Santa Barbara County, California, United States. Although located in the Los
Alamos Valley, the town of Los Alamos is usually considered to be a part of the Santa Ynez Valley community. Los Alamos is also connected to other cities
Vandenberg AFB, Lompoc, Buellton, Solvang, and other Santa Barbara County cities. It is northwest of Los Angeles and south of San Francisco. The population was
1,890 at the 2010 census, up from 1,372 at the 2000 census.
</item 33>

<item 34>
Solgränd
Solgränd (Swedish: "Sun Alley") is an alley in Gamla stan, the old town of Stockholm, Sweden. It connects the Stortorget square to the street Prästgatan. It is
a parallel street to Storkyrkobrinken, Ankargränd, Spektens gränd, and Kåkbrinken.
</item 34>

<item 35>
9th Empire Awards
The 9th Empire Awards ceremony (officially known as the Sony Ericsson Empire Awards), presented by the British film magazine "Empire", honored the best films of
2003 and took place on 4 February 2004 at The Dorchester Hotel in London, England. During the ceremony, "Empire" presented Empire Awards in nine categories as
well as three honorary awards. The Lifetime Achievement Award was renamed to Career Achievement Award this year but was reverted to its former name at its next
and last presentation. The ceremony was televised live in the United Kingdom by Sky Movies 1 with highlights and exclusive backstage interviews airing on Sky
One Mix on 5 February. English actor Bill Bailey hosted the show for the first time. The awards were sponsored by Sony Ericsson for the second consecutive year.
</item 35>

<item 36>
Santa Monica, California
Santa Monica has a bike action plan and recently launched a Bicycle sharing system in November 2015. The city is traversed by the Marvin Braude Bike Trail.
Santa Monica has received the Bicycle Friendly Community Award (Bronze in 2009, Silver in 2013) by the League of American Bicyclists. Local bicycle advocacy
organizations include Santa Monica Spoke, a local chapter of the Los Angeles County Bicycle Coalition. Santa Monica is thought to be one of the leaders for
bicycle infrastructure and programming in Los Angeles County.[citation needed]
</item 36>

<item 37>
Stockholm Arlanda Airport
Stockholm Arlanda Airport (IATA: ARN, ICAO: ESSA), is an international airport located in the Sigtuna Municipality of Sweden, near the town of Märsta, 37
kilometres (23 mi) north of Stockholm and nearly 40 kilometres (25 mi) south - east of Uppsala. The airport is located within Stockholm County and the province
of Uppland. It is the largest airport in Sweden and the third - largest airport in the Nordic countries. The airport is the major gateway to international air
travel for large parts of Sweden. Arlanda Airport was used by close to 27 million passengers in 2017, with 21.2 million international passengers and 5.5 million
domestic.
</item 37>

<item 38>
Burning Heart Records
Burning Heart Records is an independent record label formed in 1993 in Fagersta, Sweden and currently based in Örebro. It has a close affiliation with
Californian label Epitaph Records, who own the rights to distribute Burning Heart's output in North America. It also started a German office in Berlin in the
end of 2003.
</item 38>

<item 39>
Linden Hills Library
Linden Hills Library is a public library in the Linden Hills neighborhood of southwest Minneapolis, Minnesota, United States. The branch library originally
opened in 1911 on the first floor of the Lake Harriet Commercial Club building. In 1931, under the leadership of Minneapolis Public Library's chief librarian
Gratia Countryman, the library moved into its own building on 2900 West 43rd Street. Area resident Joseph Victor Vanderbilt designed the library in the Tudor
Revival style. Head librarian Edith Frost served for over thirty years. The library has also hosted community groups such as children's clubs, neighborhood
groups, and women's organizations. The library was listed on the National Register of Historic Places in 2000 and renovated in 2002.
</item 39>

<item 40>
Råslätts IP
Råslätts IP is a sports ground in Råslätt in Jönköping, Sweden. It is mostly used for bandy, soccer and track and field athletics, and serves as home ground for
Jönköping Bandy IF's bandy team and Råslätts SK's soccer team. The artificial ice rink was opened on 15 January 1988. There are plans to build a multi arena
with an indoor bandy venue, originally thought to have been completed by 2009.
</item 40>

<item 41>
Houston
In 2008, Houston received top ranking on Kiplinger's Personal Finance Best Cities of 2008 list, which ranks cities on their local economy, employment
opportunities, reasonable living costs, and quality of life. The city ranked fourth for highest increase in the local technological innovation over the
preceding 15 years, according to Forbes magazine. In the same year, the city ranked second on the annual Fortune 500 list of company headquarters, first for
Forbes magazine's Best Cities for College Graduates, and first on their list of Best Cities to Buy a Home. In 2010, the city was rated the best city for
shopping, according to Forbes.
</item 41>

<item 42>
Winhill/Losehill
Winhill/Losehill is a Swedish six-member musical band from Umeå, Sweden led by vocalist Jonas Svennem Lundberg. The band's name is taken from two mountains
located in the English village of Hope, Derbyshire, namely Win Hill and Lose Hill. It is a tribute to the location where Jonas Svennem Lundberg took part in a
folk music camp at a younger age.
</item 42>

<item 43>
Streetlight Manifesto
Streetlight Manifesto is an American Ska punk band from New Brunswick, New Jersey formed in 2002. They released their first album, "Everything Goes Numb", which
was distributed by Victory Records, on August 26, 2003. The band headlined and sold out their first concert at Rutgers University in New Brunswick, New Jersey
on December 9, 2003. Several of Streetlight Manifesto's members were well known in the New Jersey third wave ska community for their roles in past ska punk
bands from that area, primarily Kalnoky's Catch 22 and fellow New Jersey band One Cool Guy.
</item 43>

<item 44>
Långa nätter
Långa nätter is the debut album by singer-songwriter Melissa Horn, released April 30, 2008, on Sony Music Entertainment. It was produced by Lasse Englund and
Jan Radesjö. The album features the singles "Långa nätter", "En famn för mig" and "Som jag hade dig förut", a duet with Lars Winnerbäck.
</item 44>

<item 45>
List of accolades received by La La Land
La La Land received 14 nominations at the 89th Academy Awards tying records for most nominations by a single film with All About Eve (1950) and Titanic (1997).
It won six, Best Director (Chazelle), Best Actress (Stone), Best Cinematography (Sandgren), Best Original Score (Hurwitz), Best Original Song (``City of Stars
''), and Best Production Design (the Wascos). At the ceremony, the film was also incorrectly announced as the winner for Best Picture (which it lost to
Moonlight) after the presenters had been given the wrong envelope, and Chazelle became the youngest winner of the Best Director award. The film garnered a
leading seven Golden Globe Award nominations -- Best Motion Picture -- Musical or Comedy, Best Director, Best Actor -- Musical or Comedy for Gosling, Best
Actress -- Musical or Comedy, Best Screenplay, Best Original Score, and Best Original Song (`` City of Stars''). Winning all of its nominations, it became the
film with the most Golden Globe Awards.
</item 45>

<item 46>
Tunes, Norway
Tunes is a village in Bergen municipality, Norway. It is a part of the urban area Indre Arna, which has a population of 6,166.
</item 46>

<item 47>
Laisvės alėja
Laisvės Alėja (literally Liberty Boulevard or Liberty Avenue) is a prominent pedestrian street in the city of Kaunas, Lithuania. It stretches between the
St. Michael the Archangel's Byzantine-style church to the Central Post Office and Tadas Ivanauskas Zoological Museum, around the Kaunas Old Town, the oldest
section of Kaunas. For a long time it was the main commercial district of Kaunas.
</item 47>

<item 48>
Kontor Records
Kontor Records is a record label based in Hamburg, Germany. The label's artist roster includes ATB, Tiësto and Scooter. Jens Thele is the head manager of Kontor
and is also the manager of Scooter.
</item 48>

<item 49>
Ammerud
Ammerud is a part of Grorud Borough in Oslo, Norway known for its large Le Corbusier style housing blocks. The borough administration is located here.
</item 49>

<item 50>
Grans Brewery
The Grans Brewery (Grans Bryggeri AS) is a brewery founded in 1899 in Sandefjord, Norway. The bane was "Sandefjord Bryggeri og Mineralvandfabrik A/S" until
1965. After two generations of Guttorm Gran (senior and junior) in the management, Trygve Christophersen was employed as CEO in 2001.
</item 50>
=== END ITEM id=6008869e151235c7 ===

=== ITEM id=d9e90b3be6a0d538 ===
Gold sentences and facts:
Sentence 0: In May 1601, King James VI of Scotland attended the General Assembly of the Church of Scotland at St Columba's Church in Burntisland, Fife, at which proposals were put forward for a new translation of the Bible into English. Two years later, he ascended to the throne of England as King James I of England.
  Fact 0.0: In May 1601, King James VI of Scotland attended the General Assembly of the Church of Scotland at St Columba's Church in Burntisland, Fife.
  Fact 0.1: At that General Assembly, proposals were put forward for a new translation of the Bible into English.
  Fact 0.2: Two years later, James VI ascended to the throne of England as King James I of England.
Sentence 1: Various owners leased it from royal landlords and the freehold was the subject of frenzied speculation during the 17th century. By then, the old village of Eye Cross had long since fallen into decay, and the area was mostly wasteland. Needing money, James I sold off part of the Crown freehold but retained part of the site on which he established a 4-acre (16,000 m2) mulberry garden for the production of silk. (This is at the northwest corner of today's palace.) Clement Walker in Anarchia Anglicana (1649) refers to "new-erected sodoms and spintries at the Mulberry Garden at S. James's"; this suggests it may have been a place of debauchery. Eventually, in the late 17th century, the freehold was inherited from the property tycoon Sir Hugh Audley by the great heiress Mary Davies.
  Fact 1.0: Various owners leased the freehold from royal landlords.
  Fact 1.1: The freehold was the subject of frenzied speculation during the 17th century.
  Fact 1.2: By the 17th century, the old village of Eye Cross had long since fallen into decay.
  Fact 1.3: By the 17th century, the area was mostly wasteland.
  Fact 1.4: Needing money, James I sold off part of the Crown freehold.
  Fact 1.5: James I retained part of the site, on which he established a 4-acre (16,000 m2) mulberry garden for the production of silk.
  Fact 1.6: The mulberry garden is at the northwest corner of today's palace.
  Fact 1.7: Clement Walker in Anarchia Anglicana (1649) refers to 'new-erected sodoms and spintries at the Mulberry Garden at S. James's'.
  Fact 1.8: The Clement Walker reference suggests the mulberry garden may have been a place of debauchery.
  Fact 1.9: Eventually, in the late 17th century, the freehold was inherited from the property tycoon Sir Hugh Audley by the great heiress Mary Davies.

Retrieved items:
<item 1>
James Kleist
Kleist joined with Joseph Lilly, C.M., to produce a more modern English translation of the Bible than the Douai Bible then in common usage among Catholics.
Under their editorship the work was laid to produce to the "Kleist-Lilly" translation, published posthumously in 1954, although work was completed by Christmas
1948. It never gained widespread acceptance, though, and was later totally supplanted by the translations produced by the Confraternity of Christian Doctrine,
which culminated in the publication of the New American Bible in 1970.
</item 1>

<item 2>
Westminster Abbey
Until the 19th century, Westminster was the third seat of learning in England, after Oxford and Cambridge. It was here that the first third of the King James
Bible Old Testament and the last half of the New Testament were translated. The New English Bible was also put together here in the 20th century. Westminster
suffered minor damage during the Blitz on 15 November 1940.
</item 2>

<item 3>
Thomas Harrison (translator)
Thomas Harrison (1555, London – 1631) was an English Puritan scholar, a Vice-Master of Trinity College, Cambridge, and one of the translators for the King James
Version of the Bible.
</item 3>

<item 4>
King James Version
The King James Version (KJV), also known as the King James Bible (KJB) or simply the Authorized Version (AV), is an English translation of the Christian Bible
for the Church of England, begun in 1604 and completed / published in 1611. The books of the King James Version include the 39 books of the Old Testament, an
intertestamental section containing 14 books of the Apocrypha, and the 27 books of the New Testament.
</item 4>

<item 5>
Bible translations into English
Early Modern English Bible translations are of between about 1500 and 1800, the period of Early Modern English. This, the first major period of Bible
translation into the English language, began with the introduction of the Tyndale Bible. The first complete edition of his New Testament was in 1526. Tyndale
used the Greek and Hebrew texts of the New Testament (NT) and Old Testament (OT) in addition to Jerome's Latin translation. He was the first translator to use
the printing press -- this enabled the distribution of several thousand copies of his New Testament translation throughout England. Tyndale did not complete his
Old Testament translation. The first printed English translation of the whole bible was produced by Miles Coverdale in 1535, using Tyndale's work together with
his own translations from the Latin Vulgate or German text. After much scholarly debate it is concluded that this was printed in Antwerp and the colophon gives
the date as 4th October 1535. This first edition was adapted by Coverdale for his first ``authorised version '', known as the Great Bible, of 1539.
</item 5>

<item 6>
Bible translations into English
Other early printed versions were the Geneva Bible (1560), notable for being the first Bible divided into verses; the Bishop's Bible (1568), which was an
attempt by Elizabeth I to create a new authorised version; and the Authorized King James Version of 1611.
</item 6>

<item 7>
Bible translations into English
The first complete Roman Catholic Bible in English was the Douay -- Rheims Bible, of which the New Testament portion was published in Rheims in 1582 and the Old
Testament somewhat later in Douay in Gallicant Flanders. The Old Testament was completed by the time the New Testament was published, but due to extenuating
circumstances and financial issues was not published until nearly three decades later, in two editions, the first released in 1609, and the rest of the OT in
1610. In this version, the seven deuterocanonical books are mingled with the other books, rather than kept separate in an appendix.
</item 7>

<item 8>
King James Version
It was first printed by Robert Barker, the King's Printer, and was the third translation into English approved by the English Church authorities: The first had
been the Great Bible, commissioned in the reign of King Henry VIII (1535), and the second had been the Bishops' Bible, commissioned in the reign of Queen
Elizabeth I (1568). In January 1604, King James I convened the Hampton Court Conference, where a new English version was conceived in response to the problems
of the earlier translations perceived by the Puritans, a faction of the Church of England. The translation is noted for its ``majesty of style '', and has been
described as one of the most important books in English culture and a driving force in the shaping of the English - speaking world.
</item 8>

<item 9>
King James Version
In May 1601, King James VI of Scotland attended the General Assembly of the Church of Scotland at St Columba's Church in Burntisland, Fife, at which proposals
were put forward for a new translation of the Bible into English. Two years later, he ascended to the throne of England as King James I of England.
</item 9>

<item 10>
Bible translations into English
Partial Bible translations into languages of the English people can be traced back to the late 7th century, including translations into Old and Middle English.
More than 450 translations into English have been written.
</item 10>
=== END ITEM id=d9e90b3be6a0d538 ===

=== ITEM id=bfc5a994c5fbad6a ===
Gold sentences and facts:
Sentence 0: That Dam (Lao ທາດດຳ, meaning Black Stupa) is a large stupa located in Vientiane, Laos. Many Laotians believe it is inhabited by a seven-headed nāga who tried to protect them from an invasion by the Siamese army in 1827.
  Fact 0.0: That Dam is also written Lao ທາດດຳ.
  Fact 0.1: That Dam means Black Stupa.
  Fact 0.2: That Dam is a large stupa.
  Fact 0.3: That Dam is located in Vientiane, Laos.
  Fact 0.4: Many Laotians believe That Dam is inhabited by a seven-headed nāga.
  Fact 0.5: The seven-headed nāga tried to protect Laotians from an invasion by the Siamese army.
  Fact 0.6: The invasion by the Siamese army happened in 1827.
Sentence 1: The dynasty regrouped and defeated the Portuguese in 1613 and Siam in 1614. It restored a smaller, more manageable kingdom, encompassing Lower Myanmar, Upper Myanmar, Shan states, Lan Na and upper Tenasserim. The Restored Toungoo kings created a legal and political framework whose basic features would continue well into the 19th century. The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley, and greatly reduced the hereditary rights of Shan chiefs. Its trade and secular administrative reforms built a prosperous economy for more than 80 years. From the 1720s onward, the kingdom was beset with repeated Meithei raids into Upper Myanmar and a nagging rebellion in Lan Na. In 1740, the Mon of Lower Myanmar founded the Restored Hanthawaddy Kingdom. Hanthawaddy forces sacked Ava in 1752, ending the 266-year-old Toungoo Dynasty.
  Fact 1.0: The dynasty regrouped.
  Fact 1.1: The dynasty defeated the Portuguese in 1613.
  Fact 1.2: The dynasty defeated Siam in 1614.
  Fact 1.3: The dynasty restored a smaller, more manageable kingdom.
  Fact 1.4: The restored kingdom encompassed Lower Myanmar, Upper Myanmar, Shan states, Lan Na and upper Tenasserim.
  Fact 1.5: The Restored Toungoo kings created a legal and political framework.
  Fact 1.6: The basic features of that framework would continue well into the 19th century.
  Fact 1.7: The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley.
  Fact 1.8: The crown greatly reduced the hereditary rights of Shan chiefs.
  Fact 1.9: The Toungoo dynasty's trade and secular administrative reforms built a prosperous economy for more than 80 years.
  Fact 1.10: From the 1720s onward, the kingdom was beset with repeated Meithei raids into Upper Myanmar.
  Fact 1.11: From the 1720s onward, the kingdom faced a nagging rebellion in Lan Na.
  Fact 1.12: In 1740, the Mon of Lower Myanmar founded the Restored Hanthawaddy Kingdom.
  Fact 1.13: Hanthawaddy forces sacked Ava in 1752.
  Fact 1.14: The sack of Ava in 1752 ended the 266-year-old Toungoo Dynasty.
Sentence 2: The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly. The Portuguese discovery of the Cape of Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century. The Somali Muslim Ajuran Empire, allied with the Ottomans, defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern, thus proclaiming an attitude of economic independence in regard to the Portuguese.
  Fact 2.0: The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly.
  Fact 2.1: The Portuguese discovered the Cape of Good Hope in 1488.
  Fact 2.2: The Portuguese discovery of the Cape of Good Hope initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean.
  Fact 2.3: The Ottoman-Portuguese naval wars occurred throughout the 16th century.
  Fact 2.4: The Somali Muslim Ajuran Empire was allied with the Ottomans.
  Fact 2.5: The Ajuran Empire defied the Portuguese economic monopoly in the Indian Ocean.
  Fact 2.6: The Ajuran Empire defied the Portuguese monopoly by employing a new coinage.
  Fact 2.7: The new coinage followed the Ottoman pattern.
  Fact 2.8: The Ajuran Empire's coinage proclaimed an attitude of economic independence in regard to the Portuguese.
Sentence 3: Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia, bordering China, India, Bangladesh, Thailand and Laos. It lies along the Indian and Eurasian Plates, to the southeast of the Himalayas. To its west is the Bay of Bengal and to its south is the Andaman Sea. It is strategically located near major Indian Ocean shipping lanes.
  Fact 3.0: Myanmar is also known as Burma.
  Fact 3.1: Myanmar is the northwestern-most country of mainland Southeast Asia.
  Fact 3.2: Myanmar borders China, India, Bangladesh, Thailand and Laos.
  Fact 3.3: Myanmar lies along the Indian and Eurasian Plates.
  Fact 3.4: Myanmar lies to the southeast of the Himalayas.
  Fact 3.5: The Bay of Bengal is to the west of Myanmar.
  Fact 3.6: The Andaman Sea is to the south of Myanmar.
  Fact 3.7: Myanmar is strategically located near major Indian Ocean shipping lanes.

Retrieved items:
<item 1>
Cả River
The Cả River (Laotian: Nam Khan, Vietnamese: Sông Cả or better known as sông Lam or Lam River wikt:蓝) is a river in mainland Southeast Asia. It originates in
the Loi Mountains of Laos, crossing Laos's Xiangkhouang Province, Vietnam's Nghệ An and Hà Tĩnh provinces and empties into the Gulf of Tonkin, on the North
Central Coast of Vietnam, after a 512 km journey. The Cả River zone is classified as 300 km by the Vietnam Geographical Survey. The Bến Thủy bridge, crossing
into Bến Thủy, Vinh, crosses the Cả River on its Cửa Hội estuary.
</item 1>

<item 2>
Ottoman Empire
The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly. The Portuguese discovery of the Cape of
Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century. The Somali Muslim Ajuran Empire, allied
with the Ottomans, defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern, thus proclaiming
an attitude of economic independence in regard to the Portuguese.
</item 2>

<item 3>
Route 3 (Laos)
Route 3 is an important link in the north of Laos between China and Thailand. The 197 km route begins in the provincial capital Luang Namtha, Louang Namtha
Province, Laos. It runs southwestwards reaching the provincial capital of Ban Houayxay, Bokeo Province, on river Mekong. On completion of the Fourth Thai-Lao
Friendship Bridge it will end there. China is interested in improving traffic routes to Southeast Asia, to be financed with together with Thailand. China has
the main share in the expansion of highways in Laos. The Laotian section is part of the Kunming–Bangkok Expressway, which is part of the Asian Highway AH3.
</item 3>

<item 4>
Somalis
Somali people in the Horn of Africa are divided among different countries (Somalia, Djibouti, Ethiopia, and northeastern Kenya) that were artificially and some
might say arbitrarily partitioned by the former imperial powers. Pan-Somalism is an ideology that advocates the unification of all ethnic Somalis once part of
Somali empires such as the Ajuran Empire, the Adal Sultanate, the Gobroon Dynasty and the Dervish State under one flag and one nation. The Siad Barre regime
actively promoted Pan-Somalism, which eventually led to the Ogaden War between Somalia on one side, and Ethiopia, Cuba and the Soviet Union on the other.
</item 4>

<item 5>
Thailand
Thailand (/ ˈtaɪlænd / TY - land), officially the Kingdom of Thailand and formerly known as Siam (until 1939 and again from 1946 to 1948), is a country at the
centre of the Indochinese peninsula in Southeast Asia. It is bordered to the north by Myanmar and Laos, to the east by Laos and Cambodia, to the south by the
Gulf of Thailand and Malaysia, and to the west by the Andaman Sea and the southern extremity of Myanmar. Its maritime boundaries include Vietnam in the Gulf of
Thailand to the southeast, and Indonesia and India on the Andaman Sea to the southwest. The capital and largest city is Bangkok. With around 69 million people,
Thailand is the 20th-most - populous country in the world.
</item 5>

<item 6>
Ho Chi Minh trail
Hồ Chí Minh Trail Southeastern Laos Ho Chi Minh Trail, 1967 Type Logistical system Site information Controlled by National Liberation Front Site history Built
1959 -- 1975 In use 1959 -- 1975 Battles / wars Operation Barrel Roll Operation Steel Tiger Operation Tiger Hound Operation Commando Hunt Cambodian Incursion
Operation Lam Son 719 Ho Chi Minh Campaign Operation Left Jab Operation Honorable Dragon Operation Diamond Arrow Project Copper Operation Phiboonpol Operation
Sayasila Operation Bedrock Operation Thao La Operation Black Lion Garrison information Past commanders Võ Bẩm Phan Trọng Tuệ Đồng Sỹ Nguyên Hoàng Thế Thiện
Garrison 5,000 -- 60,000
</item 6>

<item 7>
Myanmar
The Burmese regime has attempted to forcibly expel Rohingya and bring in non-Rohingyas to replace them—this policy has resulted in the expulsion of
approximately half of the 800,000 Rohingya from Burma, while the Rohingya people have been described as "among the world's least wanted" and "one of the world's
most persecuted minorities." But the origin of ‘most persecuted minority’ statement is unclear.
</item 7>

<item 8>
History of Vietnam
In 207 BC, Qin warlord Triệu Đà (pinyin: Zhao Tuo) established his own independent kingdom in present - day Guangdong / Guangxi area. He proclaimed his new
kingdom as Nam Việt (pinyin: Nanyue), starting the Triệu dynasty. Triệu Đà later appointed himself a commandant of central Guangdong, closing the borders and
conquering neighboring districts and titled himself ``King of Nam Viet ''In 179 BC, he defeated King An Dương Vương and annexed Âu Lạc.
</item 8>

<item 9>
Laotian diaspora
The Laotian diaspora consists of roughly 800,000 (2.5 million estimated 2018 by Seangdao Somsy LHK LLX) people, both descendants of early emigrants from Laos,
as well as more recent refugees who escaped the country following its communist takeover as a result of the Laotian Civil War. The overwhelming majority of
overseas Laotians live in just three countries: Thailand, the United States, and France.
</item 9>

<item 10>
Ogaden War
As Somalia gained military strength, Ethiopia grew weaker. In September 1974, Emperor Haile Selassie had been overthrown by the Derg (the military council),
marking a period of turmoil. The Derg quickly fell into internal conflict to determine who would have primacy. Meanwhile, various anti-Derg as well as
separatist movements began throughout the country. The regional balance of power now favoured Somalia.
</item 10>
=== END ITEM id=bfc5a994c5fbad6a ===

=== ITEM id=c8b97f3eff603487 ===
Gold sentences and facts:
Sentence 0: Brian Thomas Moynihan (born October 19, 1959) is an American lawyer, businessman and the chairman and CEO of Bank of America. He joined the board of directors, following his promotion to president and CEO in 2010.
  Fact 0.0: Brian Thomas Moynihan (born October 19, 1959) is an American lawyer and businessman.
  Fact 0.1: Brian Thomas Moynihan is the chairman and CEO of Bank of America.
  Fact 0.2: Brian Thomas Moynihan joined the board of directors following his promotion to president and CEO in 2010.
Sentence 1: Boston is an intellectual, technological, and political center but has lost some important regional institutions, including the acquisition of The Boston Globe by The New York Times, and the loss to mergers and acquisitions of local financial institutions such as FleetBoston Financial, which was acquired by Charlotte-based Bank of America in 2004. Boston-based department stores Jordan Marsh and Filene's have both been merged into the Cincinnati–based Macy's. Boston has experienced gentrification in the latter half of the 20th century, with housing prices increasing sharply since the 1990s. Living expenses have risen, and Boston has one of the highest costs of living in the United States, and was ranked the 129th most expensive major city in the world in a 2011 survey of 214 cities. Despite cost of living issues, Boston ranks high on livability ratings, ranking 36th worldwide in quality of living in 2011 in a survey of 221 major cities.
  Fact 1.0: Boston is an intellectual, technological, and political center.
  Fact 1.1: Boston has lost some important regional institutions.
  Fact 1.2: Boston lost The Boston Globe through its acquisition by The New York Times.
  Fact 1.3: Boston lost local financial institutions such as FleetBoston Financial through mergers and acquisitions.
  Fact 1.4: FleetBoston Financial was acquired by Charlotte-based Bank of America in 2004.
  Fact 1.5: Boston-based department stores Jordan Marsh and Filene's have both been merged into the Cincinnati-based Macy's.
  Fact 1.6: Boston has experienced gentrification in the latter half of the 20th century.
  Fact 1.7: Housing prices in Boston have increased sharply since the 1990s.
  Fact 1.8: Living expenses in Boston have risen.
  Fact 1.9: Boston has one of the highest costs of living in the United States.
  Fact 1.10: Boston was ranked the 129th most expensive major city in the world in a 2011 survey of 214 cities.
  Fact 1.11: Despite cost of living issues, Boston ranks high on livability ratings.
  Fact 1.12: Boston ranked 36th worldwide in quality of living in 2011 in a survey of 221 major cities.

Retrieved items:
<item 1>
PizzaExpress
PizzaExpress was floated on the London Stock Exchange in 1993 with franchises opening across the UK. UK franchises were then bought back en masse in 1996. TDR
Capital and Capricorn Associates then bought the company in 2003 turning it private again. In 2005, PizzaExpress floated on the London Stock Exchange, as part
of the Gondola Holdings PLC. It was then bought by private equity group Cinven as the Gondola Group in 2007. On 12 July 2014 it was announced that Chinese group
Hony Capital had bought PizzaExpress for £900m.
</item 1>

<item 2>
Adtranz
The company was created in 1996 in the merger of Daimler-Benz's and ABB's rail equipment manufacturing facilities. In 1999 DaimlerChrysler (now Daimler AG)
bought ABB's shares and changed its official name to "DaimlerChrysler Rail Systems". Bombardier Transportation acquired the company in 2001, at which time
Adtranz was the world's second largest manufacturer of such equipment. The acquisition significantly increased the size of Bombardier's rail industry holdings
making Bombardier the largest rail equipment manufacturer in the world.
</item 2>

<item 3>
Richmond, Virginia
Other Fortune 500 companies, while not headquartered in the area, do have a major presence. These include SunTrust Bank (based in Atlanta), Capital One
Financial Corporation (officially based in McLean, Virginia, but founded in Richmond with its operations center and most employees in the Richmond area), and
the medical and pharmaceutical giant McKesson (based in San Francisco). Capital One and Altria company's Philip Morris USA are two of the largest private
Richmond-area employers. DuPont maintains a production facility in South Richmond known as the Spruance Plant. UPS Freight, the less-than-truckload division of
UPS and formerly known as Overnite Transportation, has its corporate headquarters in Richmond.
</item 3>

<item 4>
History of the Puritans in North America
Other Puritans were convinced that New England could provide a religious refuge, and the enterprise was reorganized as the Massachusetts Bay Company. In March
1629, it succeeded in obtaining from King Charles a royal charter for the establishment of the Massachusetts Bay Colony. In 1630, the first ships of the Great
Puritan Migration sailed to the New World, led by John Winthrop.
</item 4>

<item 5>
Fisher Brothers
Fisher Brothers is a real estate firm in New York City. It was formed by Martin Fisher in 1915, soon joined by his brothers Larry (born 1907), and Zachary (born
1910). The Fisher family has substantial real estate holdings in New York City and elsewhere and are considered one of the "royal families" of New York real
estate, alongside such clans as the Dursts, Roses, Rudins, and Tishmans. The family's fortune was estimated at $800 million in 1988.
</item 5>

<item 6>
McAfee
On January 4, 2006, the Securities and Exchange Commission filed suit against McAfee for overstating its 1998–2000 net revenue by US$622,000,000. Without
admitting any wrongdoing, McAfee simultaneously settled the complaint, and agreed to pay a $50 million penalty and rework its accounting practices. The fine was
for accounting fraud; known as channel stuffing that served to inflate their revenue to their investors.
</item 6>

<item 7>
John G. Shedd
Born on a New Hampshire farm, Shedd arrived in Chicago, Illinois in 1871 and began working as a stock clerk for Marshall Field. By 1901, he had worked his way
up to a vice-presidency and took over as president upon Field's death in 1906. Field himself described Shedd as "the greatest merchant in the United States,"
and, indeed, under Shedd's presidency Marshall Field & Company became the largest store in Chicago and the largest wholesale and dry goods company in the world.
</item 7>

<item 8>
Abraham & Straus
BULLET::::- 1900's - Federated Department Stores, Inc. was formed in 1900 as a holding company by several family-owned department stores, including Abraham &
Straus, F&R Lazarus & Co. (along with its Cincinnati-based subsidiary, Shillito's), and Filene's of Boston. Corporate offices established in Columbus, Ohio,
later moved to Cincinnati. In 1992, Federated Department Stores merges with Allied Stores Corporation. The A&S and Jordan Marsh divisions were consolidated,
forming the A&S/Jordan Marsh division, headquartered in Brooklyn, NY. Early in the new year, Macy's files for bankruptcy protection under Chapter 11. In 1994
the Federated Department Stores acquired the now bankrupt R.H. Macy & Company and combines Macy's, headquartered in New York City, with A&S/Jordan Marsh. In
1995, the name Abraham & Straus is dropped in favor of the more widely known name Macy's, and Macy's East is formed. Other A&S locations were converted to
Stern's.
</item 8>

<item 9>
Premier League
The Football Association Premier League Ltd (FAPL) is operated as a corporation and is owned by the 20 member clubs. Each club is a shareholder, with one vote
each on issues such as rule changes and contracts. The clubs elect a chairman, chief executive, and board of directors to oversee the daily operations of the
league. The Football Association is not directly involved in the day - to - day operations of the Premier League, but has veto power as a special shareholder
during the election of the chairman and chief executive and when new rules are adopted by the league.
</item 9>

<item 10>
Harley-Davidson
In 1981, AMF sold the company to a group of 13 investors led by Vaughn Beals and Willie G. Davidson for $80 million. Inventory was strictly controlled using the
just - in - time system.
</item 10>

<item 11>
Boston
A global city, Boston is placed among the top 30 most economically powerful cities in the world. Encompassing $363 billion, the Greater Boston metropolitan area
has the sixth-largest economy in the country and 12th-largest in the world.
</item 11>

<item 12>
Benjamin Franklin Bailey
A native of Sheridan, Michigan, Benjamin Franklin Bailey studied electrical engineering at the University of Michigan and later held the positions of chief
engineer of the Fairbanks Morse Electrical Manufacturing Company and Howell Electrical Motor Company, director of Bailey Electrical Company, and vice-president
and director of the Fremont Motor Corporation.
</item 12>

<item 13>
We Buy Any Car
We Buy Any Car Limited Type Limited company Industry Automotive industry Headquarters Farnham, Surrey, United Kingdom Number of locations 210 + branches (2015)
Revenue £557m (2014) Owner BCA Market Place PLC Number of employees 386 (2015) Parent BCA Website www.webuyanycar.com
</item 13>

<item 14>
Chris Gardner
Christopher Paul Gardner (born February 9, 1954) is an American businessman, investor, stockbroker, motivational speaker, author, and philanthropist who, during
the early 1980s, struggled with homelessness while raising his toddler son, Christopher Gardner Jr. Gardner's book of memoirs, The Pursuit of Happyness, was
published in May 2006. The 2006 motion picture The Pursuit of Happyness, directed by Gabriele Muccino and starring Will Smith is based on the book.
</item 14>

<item 15>
RBC Bank
On June 19, 2011, PNC Financial Services agreed to buy RBC Bank USA from Royal Bank of Canada for $3.45 billion. The sale of RBC Bank closed in March 2012. Upon
acquisition, all RBC Bank branches were rebranded as PNC branches and the RBC Bank brand became dormant for US customers.
</item 15>

<item 16>
Standard Insurance Company
Standard Insurance Company, also branded as The Standard, is an American insurance and financial company which is a subsidiary of StanCorp Financial Group,
headquartered in Portland, Oregon. On July 23, 2015, Meiji Yasuda, a Japanese mutual insurance group, made an offer to purchase Stancorp Financial for $5
billion. The transaction was completed in the first quarter of 2016.
</item 16>

<item 17>
We Buy Any Car
We Buy Any Car Limited Type Limited company Industry Automotive industry Headquarters Manchester, United Kingdom Number of locations 210 + branches (2015)
Revenue £557m (2014) Owner BCA Market Place PLC Number of employees 386 (2015) Parent BCA Website www.webuyanycar.com
</item 17>

<item 18>
Cyprus Popular Bank
She tendered her resignation due to disagreements, with the Governor of the Central Bank of Cyprus and the Central Bank Board members, who amended the lawyers
of the legacy entity, without consulting her. Veteran banker Chris Pavlou who is an expert in Treasury and risk management took over as Special Administrator of
the legacy entity in April 2015 until December 2016. The legacy entity is pursuing legal action against former major shareholder Marfin Investment Group.
</item 18>

<item 19>
Ken Hachikian
He received his BA in Economics and MBA from Harvard University. As a financial and operating executive, he worked for 9 years with The Boston Consulting Group,
advising Fortune 1000 companies on corporate, financial and operational strategies. From 1991 to 1994, Hachikian served as President of LINC Scientific Leasing,
Inc., and, from 1983 to 1989, as President and CEO of Wellesley Medical Management, Inc. He is the Board Chairman of the Cambridge Heart, Inc.
</item 19>

<item 20>
Unisys
Unisys was formed in 1986 through the merger of mainframe corporations Sperry and Burroughs, with Burroughs buying Sperry for $4.8 billion. The name was chosen
from over 31,000 submissions in an internal competition when Christian L Machen submitted the word "Unisys" which was composed of parts of the words "united",
"information" and "systems".
</item 20>

<item 21>
Nicolas Merindol
Nicolas Mérindol (born 1961 in Cambrai in the Nord Department, France), was the former CEO of the Groupe Caisse d’Épargne. Since July 2012 he has been the
Chairman and Partner of Amilton, a financial services group. He was formerly the Vice-Chairman for France of Banca Leonardo, a position he took up in January
2010. He has also served as the Chairman of Constructa Asset Management’s Board of Directors since December 2012.
</item 21>

<item 22>
Paul Saleh
Paul N. Saleh (born 1957), is an American business executive who served as the Chief Financial Officer (CFO) and Executive Vice President for Nextel
Communications. He later served as interim chief executive officer (CEO) of Sprint Nextel Corporation in late 2007 and as the company's CFO from 2001 to 2008.
In November, 2010 Mr. Saleh was named Gannett's Chief Financial Officer. In May, 2012 Mr. Saleh was named CSC's Chief Financial Officer and currently holds this
position.
</item 22>

<item 23>
Tanzania
Countrywide, sued by California Attorney General Jerry Brown for "unfair business practices" and "false advertising" was making high cost mortgages "to
homeowners with weak credit, adjustable rate mortgages (ARMs) that allowed homeowners to make interest-only payments". When housing prices decreased, homeowners
in ARMs then had little incentive to pay their monthly payments, since their home equity had disappeared. This caused Countrywide's financial condition to
deteriorate, ultimately resulting in a decision by the Office of Thrift Supervision to seize the lender.
</item 23>

<item 24>
Dominion Enterprises
Dominion Enterprises is a Norfolk, Virginia-based media and information services company for the automotive, real estate, and travel industries. It has Internet
and printed media operations. Dominion Enterprises was established in September 2006 by Landmark Media Enterprises (formerly Landmark Communications), following
a division of assets of its predecessor company, Trader Publishing, between shared owners Landmark and Cox Enterprises. In September 2017, Dominion Enterprises
sold ForRent.com to CoStar Group for $350 million in cash and $35 million worth of stock. In May 2017, Dominion Domains, division of Dominion Enterprises,
launched new website servicing the domain name industry.
</item 24>

<item 25>
Dell
Dell was listed at number 51 in the Fortune 500 list, until 2014. After going private in 2013, the newly confidential nature of its financial information
prevents the company from being ranked by Fortune. In 2014 it was the third largest PC vendor in the world after Lenovo and HP. Dell is currently the #1 shipper
of PC monitors in the world. Dell is the sixth largest company in Texas by total revenue, according to Fortune magazine. It is the second largest non-oil
company in Texas – behind AT&T – and the largest company in the Greater Austin area. It was a publicly traded company (NASDAQ: DELL), as well as a component of
the NASDAQ-100 and S&P 500, until it was taken private in a leveraged buyout which closed on October 30, 2013.
</item 25>

<item 26>
Chris Klaus
Christopher W. Klaus (born 1973 in Sarasota, Florida) is an American technology entrepreneur. He was founder and CTO of Internet Security Systems (ISS), a
company which he started in the early 1990s, and then sold to IBM in 2006 for $1.3B. As of 2016, he is the CEO of Kaneva, a game company which he founded in
2004, and also the main financier for multiple business accelerators in the Atlanta area.
</item 26>

<item 27>
Dell
Dell announced a change campaign called "Dell 2.0," reducing the number of employees and diversifying the company's products. While chairman of the board after
relinquishing his CEO position, Michael Dell still had significant input in the company during Rollins' years as CEO. With the return of Michael Dell as CEO,
the company saw immediate changes in operations, the exodus of many senior vice-presidents and new personnel brought in from outside the company. Michael Dell
announced a number of initiatives and plans (part of the "Dell 2.0" initiative) to improve the company's financial performance. These include elimination of
2006 bonuses for employees with some discretionary awards, reduction in the number of managers reporting directly to Michael Dell from 20 to 12, and reduction
of "bureaucracy". Jim Schneider retired as CFO and was replaced by Donald Carty, as the company came under an SEC probe for its accounting practices.
</item 27>

<item 28>
Gerald Koocher
Gerald Koocher earned an undergraduate degree in psychology from Boston University in 1968. He completed a master's degree (1970) and Ph.D. (1972) in clinical
psychology from the University of Missouri. He worked full-time at Boston's Children's Hospital from 1971 to 2001, ultimately serving as chief of psychology.
While at Boston Children's, he was an associate professor at Harvard Medical School. In June 2001 he became a professor and dean of the School of Nursing and
Health Sciences at Simmons College in Boston. He later served as associate provost at Simmons, while continuing part-time service at Boston Children's Hospital
and Harvard Medical School. He began serving as dean of the College of Science and Health at DePaul University on July 1, 2013. In September, 2018 he began
serving as Provost and Senior Vice President for Academic Affairs at Quincy College.
https://www.patriotledger.com/news/20180717/quincy-college-hires-first-ever-provost
</item 28>

<item 29>
Bank of America
In 2004, Bank of America announced it would purchase Boston - based bank FleetBoston Financial for $47 billion in cash and stock. By merging with Bank of
America, all of its banks and branches were given the Bank of America logo. At the time of merger, FleetBoston was the seventh largest bank in United States
with $197 billion in assets, over 20 million customers and revenue of $12 billion. Hundreds of FleetBoston workers lost their jobs or were demoted, according to
The Boston Globe.
</item 29>

<item 30>
Roush Fenway Racing
Roush Fenway Racing, originally Roush Racing, is an American professional stock car racing team that currently competes in the Monster Energy NASCAR Cup Series,
and the Xfinity Series. Once one of NASCAR's largest premier racing teams, Roush runs teams in the Monster Energy Cup Series, Xfinity Series, and formerly in
the Camping World Truck Series and ARCA Racing Series. In the NASCAR Cup Series, the team fields the No. 6 Ford Fusion full - time for Trevor Bayne, and the No.
17 Fusion full - time for Ricky Stenhouse Jr. In the Xfinity Series, the team currently fields the No. 16 Ford Mustang full - time for Ryan Reed, and the No. 60
Mustang part - time for Ty Majeski
</item 30>

<item 31>
Brunswick Boat Group
The Brunswick Boat Group, headquartered in Knoxville, Tennessee, United States, is the largest maker of pleasure boats in the world. The company's net sales
were US$1.7 billion in 2008, and US$1.0 billion in 2012. The Boat Group makes Sea Ray, Bayliner and Meridian pleasure boats; Boston Whaler offshore fishing
boats; and Crestliner, Cypress Cay, Harris (formerly FloteBote), Lowe, Lund, Princecraft fishing, deck and pontoon boats. Brunswick is one of the largest boat
makers by units in Europe, with Quicksilver, Uttern and Valiant boat brands. In New Zealand, Brunswick also owns the Rayglass boat brand. Brunswick markets its
specialty boats through Brunswick Commercial and Government Products. Attwood and Kellogg boat parts and accessories, once a part of the group, are now a part
of the Mercury Marine group.
</item 31>

<item 32>
British Aerospace
The GEC merger to create a UK company compared to what would have been an Anglo-German firm, made the possibility of further penetration of the United States
(US) defence market more likely. The company, initially called "New British Aerospace", was officially formed on 30 November 1999 and known as BAE Systems.
</item 32>

<item 33>
MicroProse
In 1993, the company lost most of their UK-based personnel and became a subsidiary of Spectrum HoloByte. Subsequent cuts and corporate policies led to Sid
Meier, Jeff Briggs and Brian Reynolds leaving and forming Firaxis Games in 1996, as MicroProse closed its ex-Simtex development studio in Austin, Texas. In
1998, following an unsuccessful buyout attempt by GT Interactive Software, the struggling MicroProse (Spectrum HoloByte) became a wholly owned subsidiary of
Hasbro Interactive and its development studios in Alameda, California and Chapel Hill, North Carolina were closed the following year. In 2001, MicroProse ceased
to exist as an entity and Hasbro Interactive sold the MicroProse intellectual properties to Infogrames Entertainment, SA. MicroProse UK's former main office in
Chipping Sodbury was closed in 2002, followed by the company's former headquarters in Hunt Valley, Maryland in 2003.
</item 33>

<item 34>
Bank of America Home Loans
On January 11, 2008, Bank of America announced that it planned to purchase Countrywide Financial for $4.1 billion in stock. On June 5, 2008, Bank of America
Corporation announced it had received approval from the Board of Governors of the Federal Reserve System to purchase Countrywide Financial Corporation. Then, on
June 25, 2008, Countrywide announced it had received the approval of 69% of its shareholders to the planned merger with Bank of America. On July 1, 2008, Bank
of America Corporation completed its purchase of Countrywide Financial Corporation. In 1997, Countrywide had spun off Countrywide Mortgage Investment as an
independent company called IndyMac Bank. Federal regulators seized IndyMac on July 11, 2008, after a week - long bank run.
</item 34>

<item 35>
John W. Henry
John William Henry II (born September 13, 1949) is an American businessman and investor and the founder of John W. Henry & Company, an investment management
firm. He is the principal owner of The Boston Globe, the Boston Red Sox and Liverpool Football Club and co-owner of Roush Fenway Racing. In March 2006, Boston
Magazine estimated Henry's net worth at $1.1 billion but noted that his company had recently experienced difficulties. In November 2012, the company announced
that it would stop managing clients' money by the end of the year, and Henry confirmed that total assets under the firm's management had fallen from $2.5
billion in 2006 to less than $100 million as of late 2012. As of July 2017, Forbes estimated his net worth to be $2.6 billion.
</item 35>

<item 36>
Brian Moynihan
Brian Thomas Moynihan (born October 19, 1959) is an American lawyer, businessman and the chairman and CEO of Bank of America. He joined the board of directors,
following his promotion to president and CEO in 2010.
</item 36>

<item 37>
Bank of America Home Loans
Bank of America Home Loans is the mortgage unit of Bank of America. In 2008, Bank of America purchased the failing Countrywide Financial for $4.1 billion. In
2006, Countrywide financed 20% of all mortgages in the United States, at a value of about 3.5% of United States GDP, a proportion greater than any other single
mortgage lender.
</item 37>

<item 38>
Michael F. Flaherty
Michael F. Flaherty (born 1969) is an at-large member of the Boston City Council. Flaherty is a member of the United States Democratic Party. He was elected
Boston City Council Vice President in 2001 and Boston City Council President from 2002 to 2006.
</item 38>

<item 39>
Seattle
Prior to moving its headquarters to Chicago, aerospace manufacturer Boeing (#30) was the largest company based in Seattle. Its largest division is still
headquartered in nearby Renton, and the company has large aircraft manufacturing plants in Everett and Renton, so it remains the largest private employer in the
Seattle metropolitan area. Former Seattle Mayor Greg Nickels announced a desire to spark a new economic boom driven by the biotechnology industry in 2006. Major
redevelopment of the South Lake Union neighborhood is underway, in an effort to attract new and established biotech companies to the city, joining biotech
companies Corixa (acquired by GlaxoSmithKline), Immunex (now part of Amgen), Trubion, and ZymoGenetics. Vulcan Inc., the holding company of billionaire Paul
Allen, is behind most of the development projects in the region. While some see the new development as an economic boon, others have criticized Nickels and the
Seattle City Council for pandering to Allen's interests at taxpayers' expense. Also in 2006, Expansion Magazine ranked Seattle among the top 10 metropolitan
areas in the nation for climates favorable to business expansion.
</item 39>

<item 40>
Boston
Boston is an intellectual, technological, and political center but has lost some important regional institutions, including the acquisition of The Boston Globe
by The New York Times, and the loss to mergers and acquisitions of local financial institutions such as FleetBoston Financial, which was acquired by
Charlotte-based Bank of America in 2004. Boston-based department stores Jordan Marsh and Filene's have both been merged into the Cincinnati–based Macy's. Boston
has experienced gentrification in the latter half of the 20th century, with housing prices increasing sharply since the 1990s. Living expenses have risen, and
Boston has one of the highest costs of living in the United States, and was ranked the 129th most expensive major city in the world in a 2011 survey of 214
cities. Despite cost of living issues, Boston ranks high on livability ratings, ranking 36th worldwide in quality of living in 2011 in a survey of 221 major
cities.
</item 40>

<item 41>
The Ritz-Carlton Hotel Company
Blackstone Real Estate Acquisitions of New York bought The Ritz - Carlton Boston at auction for $75 million in February 1998. A month later, Marriott
International of Bethesda, Maryland, acquired the hotel from Blackstone for $100 million. Marriott, which franchises and manages Marriott's 325,000 rooms, then
bought The Ritz - Carlton Hotel Co. and rights to The Ritz - Carlton name worldwide from W.B. Johnson for $290 million in a two - part transaction completed in
1998.
</item 41>

<item 42>
Ketil Lenning
Ketil Lenning graduated from the Texas A&M University with a Bachelor of Science in 1974. He became the chief operating officer of Odfjell Drilling in 2001 and
chief executive officer in 2005. He is also chairman of the board of Odfjell Invest. Lenning has over 15 years of experience from oil companies and in addition
has 13 years' experience within maritime drilling and oil production with companies such as Smedvig.
</item 42>

<item 43>
Cyprus Popular Bank
Cyprus Popular Bank (from 2006 to 2011 known as Marfin Popular Bank) was the second largest banking group in Cyprus behind the Bank of Cyprus until it was
'shuttered' in March 2013 and split into two parts. The 'good' Cypriot part was merged into the Bank of Cyprus (including insured deposits under 100,000 Euro)
and the 'bad' part or legacy entity holds all the overseas operations as well as uninsured deposits above 100,000 Euro, old shares and bonds. The uninsured
depositors were subject to a bail-in and became the new shareholders of the legacy entity. As at May 2017, the legacy entity is one of the largest shareholders
of Bank of Cyprus with 4.8% but does not hold a board seat. All the overseas operations, of the now defunct Cyprus Popular Bank, are also held by the legacy
entity, until they are sold by the Special Administrator, at first Ms Andri Antoniadou, who ran the legacy entity for two years, from March 2013 until 3 March
2015.
</item 43>

<item 44>
Kingfisher plc
Kingfisher plc is a British multinational retailing company headquartered in London, with regional offices located across the United Kingdom and Republic of
Ireland. It is the largest home improvement retailer in Europe, and the third largest in the world (behind The Home Depot and Lowe's).
</item 44>

<item 45>
Wences Casares
Casares was the founder and CEO of Lemon Wallet, a digital wallet platform. In 2013 the American firm LifeLock bought Lemon for about $43 million (US).
</item 45>

<item 46>
James J. Schiro
James Joseph Schiro (January 2, 1946 – August 13, 2014) was an American businessman who became CEO of PriceWaterhouseCoopers and Zurich Financial Services and
was a director of number of multinational companies including of Pepsico, Philips and Goldman Sachs.
</item 46>

<item 47>
Tilman Fertitta
Tilman Joseph Fertitta (born June 25, 1957) is an American businessman and television personality. He is the chairman, CEO, and sole owner of Landry's, Inc.,
one of the largest restaurant corporations in the United States. In 2013, his net worth was estimated at $2.4 billion, placing him at No. 235 on the Forbes 400
list of the wealthiest Americans; Forbes calls him the ``World's Richest Restaurateur ''.
</item 47>

<item 48>
Money Monster
Flamboyant television financial expert Lee Gates is in the midst of the latest edition of his show, Money Monster. Less than 24 hours earlier, IBIS Clear
Capital's stock inexplicably cratered, apparently due to a glitch in a trading algorithm, costing investors $800 million. Lee planned to have IBIS CEO Walt
Camby appear for an interview about the crash, but Camby unexpectedly left for a business trip to Geneva.
</item 48>

<item 49>
Gerald Rosenfeld
Gerald Rosenfeld is an American businessman, academic, and investment banker. He is well known as the former Head of Investment Banking of Lazard and as the
former CEO of Rothschild North-America from 2000 to 2007. He is currently an Adjunct Professor of Finance at New York University Stern School of Business,
teaching in their Executive Education Open Enrollment program, Integrated Law and Business Financial Risk Management. Until February 2011, Rosenfeld continued
to work at Rothschild in the capacity of senior advisor. In 2011, he returned to Lazard as a senior executive.
</item 49>

<item 50>
David A. Galloway
David A. Galloway (born 1943), a Canadian, was the CEO of Torstar and was chairman of the board of Bank of Montreal from 2004 to 2012, which is also known as
BMO Financial Group.
</item 50>
=== END ITEM id=c8b97f3eff603487 ===
