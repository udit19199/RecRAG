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

This file has 5 items.

=== ITEM id=bc8dff91291b36a4 ===
Gold sentences and facts:
Sentence 0: Clara Peeters (fl. 1607–1621) was a still-life painter who came from Antwerp and trained in the tradition of Flemish Baroque painting, but probably made her career mostly in the new Dutch Republic, as part of Dutch Golden Age painting. Many aspects of her life and work remain very unclear, especially outside the period 1607 to 1621 from which period dated paintings are known. As Seymour Slive puts it "Not a single uncontested document has surfaced about her life but there is reason to believe she was active in both Flanders and Holland."
  Fact 0.0: Clara Peeters (fl. 1607–1621) was a still-life painter.
  Fact 0.1: Clara Peeters came from Antwerp.
  Fact 0.2: Clara Peeters trained in the tradition of Flemish Baroque painting.
  Fact 0.3: Clara Peeters probably made her career mostly in the new Dutch Republic, as part of Dutch Golden Age painting.
  Fact 0.4: Many aspects of Clara Peeters's life and work remain very unclear, especially outside the period 1607 to 1621.
  Fact 0.5: Dated paintings by Clara Peeters are known from the period 1607 to 1621.
  Fact 0.6: Seymour Slive said: 'Not a single uncontested document has surfaced about her life but there is reason to believe she was active in both Flanders and Holland.'
Sentence 1: After the revocation of the Edict of Nantes, the Dutch Republic received the largest group of Huguenot refugees, an estimated total of 75,000 to 100,000 people. Amongst them were 200 clergy. Many came from the region of the Cévennes, for instance, the village of Fraissinet-de-Lozère. This was a huge influx as the entire population of the Dutch Republic amounted to ca. 2 million at that time. Around 1700, it is estimated that nearly 25% of the Amsterdam population was Huguenot.[citation needed] In 1705, Amsterdam and the area of West Frisia were the first areas to provide full citizens rights to Huguenot immigrants, followed by the Dutch Republic in 1715. Huguenots intermarried with Dutch from the outset.
  Fact 1.0: After the revocation of the Edict of Nantes, the Dutch Republic received the largest group of Huguenot refugees.
  Fact 1.1: The Dutch Republic received an estimated 75,000 to 100,000 Huguenot refugees after the revocation of the Edict of Nantes.
  Fact 1.2: The Huguenot refugees included 200 clergy.
  Fact 1.3: Many Huguenot refugees came from the region of the Cévennes, for instance the village of Fraissinet-de-Lozère.
  Fact 1.4: The influx of Huguenots was huge because the entire population of the Dutch Republic amounted to ca. 2 million at that time.
  Fact 1.5: Around 1700, it is estimated that nearly 25% of the Amsterdam population was Huguenot.
  Fact 1.6: In 1705, Amsterdam and the area of West Frisia were the first areas to provide full citizens rights to Huguenot immigrants.
  Fact 1.7: In 1715, the Dutch Republic followed Amsterdam and West Frisia in providing full citizens rights to Huguenot immigrants.
  Fact 1.8: Huguenots intermarried with Dutch from the outset.

Retrieved items:
<item 1>
Huguenots
In the early years, many Huguenots also settled in the area of present-day Charleston, South Carolina. In 1685, Rev. Elie Prioleau from the town of Pons in
France, was among the first to settle there. He became pastor of the first Huguenot church in North America in that city. After the Revocation of the Edict of
Nantes in 1685, several Huguenot families of Norman and Carolingian nobility and descent, including Edmund Bohun of Suffolk England from the Humphrey de Bohun
line of French royalty descended from Charlemagne, Jean Postell of Dieppe France, Alexander Pepin, Antoine Poitevin of Orsement France, and Jacques de Bordeaux
of Grenoble, immigrated to the Charleston Orange district. They were very successful at marriage and property speculation. After petitioning the British Crown
in 1697 for the right to own land in the Baronies, they prospered as slave owners on the Cooper, Ashepoo, Ashley and Santee River plantations they purchased
from the British Landgrave Edmund Bellinger. Some of their descendants moved into the Deep South and Texas, where they developed new plantations.
</item 1>

<item 2>
Huguenots
The revocation forbade Protestant services, required education of children as Catholics, and prohibited emigration. It proved disastrous to the Huguenots and
costly for France. It precipitated civil bloodshed, ruined commerce, and resulted in the illegal flight from the country of hundreds of thousands of
Protestants, many of whom became intellectuals, doctors and business leaders in Britain as well as Holland, Prussia, and South Africa. Four thousand emigrated
to the North American colonies, where they settled in New York and Virginia, especially. The English welcomed the French refugees, providing money from both
government and private agencies to aid their relocation. Those Huguenots who stayed in France became Catholics and were called "new converts".
</item 2>

<item 3>
Huguenots in South Africa
On 31 December 1687 a group of Huguenots set sail from France as the first of the large scale emigration of Huguenots to the Cape of Good Hope, which took place
during 1688 and 1689. In total some 180 Huguenots from France, and 18 Walloons from the present - day Belgium, eventually settled at the Cape of Good Hope. A
notable example of this is the emigration of Huguenots from La Motte d'Aigues in Provence, France. After this large scale emigration, individual Huguenot
immigrant families arrived at the Cape of Good Hope as late as the first quarter of the 18th century, and the state - subsidised emigration of Huguenots was
stopped in 1706.
</item 3>

<item 4>
Huguenots
After the revocation of the Edict of Nantes, the Dutch Republic received the largest group of Huguenot refugees, an estimated total of 75,000 to 100,000 people.
Amongst them were 200 clergy. Many came from the region of the Cévennes, for instance, the village of Fraissinet-de-Lozère. This was a huge influx as the entire
population of the Dutch Republic amounted to ca. 2 million at that time. Around 1700, it is estimated that nearly 25% of the Amsterdam population was
Huguenot.[citation needed] In 1705, Amsterdam and the area of West Frisia were the first areas to provide full citizens rights to Huguenot immigrants, followed
by the Dutch Republic in 1715. Huguenots intermarried with Dutch from the outset.
</item 4>

<item 5>
Huguenots
One of the most prominent Huguenot refugees in the Netherlands was Pierre Bayle. He started teaching in Rotterdam, where he finished writing and publishing his
multi-volume masterpiece, Historical and Critical Dictionary. It became one of the 100 foundational texts of the US Library of Congress. Some Huguenot
descendants in the Netherlands may be noted by French family names, although they typically use Dutch given names. Due to the Huguenots' early ties with the
leadership of the Dutch Revolt and their own participation, some of the Dutch patriciate are of part-Huguenot descent. Some Huguenot families have kept alive
various traditions, such as the celebration and feast of their patron Saint Nicolas, similar to the Dutch Sint Nicolaas (Sinterklaas) feast.
</item 5>

<item 6>
Clara Peeters
Clara Peeters (fl. 1607–1621) was a still-life painter who came from Antwerp and trained in the tradition of Flemish Baroque painting, but probably made her
career mostly in the new Dutch Republic, as part of Dutch Golden Age painting. Many aspects of her life and work remain very unclear, especially outside the
period 1607 to 1621 from which period dated paintings are known. As Seymour Slive puts it "Not a single uncontested document has surfaced about her life but
there is reason to believe she was active in both Flanders and Holland."
</item 6>

<item 7>
Huguenots
Some Huguenots fought in the Low Countries alongside the Dutch against Spain during the first years of the Dutch Revolt (1568–1609). The Dutch Republic rapidly
became a destination for Huguenot exiles. Early ties were already visible in the "Apologie" of William the Silent, condemning the Spanish Inquisition, which was
written by his court minister, the Huguenot Pierre L'Oyseleur, lord of Villiers. Louise de Coligny, daughter of the murdered Huguenot leader Gaspard de Coligny,
married William the Silent, leader of the Dutch (Calvinist) revolt against Spanish (Catholic) rule. As both spoke French in daily life, their court church in
the Prinsenhof in Delft held services in French. The practice has continued to the present day. The Prinsenhof is one of the 14 active Walloon churches of the
Dutch Reformed Church.
</item 7>

<item 8>
Huguenots
Individual Huguenots settled at the Cape of Good Hope from as early as 1671 with the arrival of François Villion (Viljoen). The first Huguenot to arrive at the
Cape of Good Hope was however Maria de la Queillerie, wife of commander Jan van Riebeeck (and daughter of a Walloon church minister), who arrived on 6 April
1652 to establish a settlement at what is today Cape Town. The couple left for the Far East ten years later. On 31 December 1687 the first organised group of
Huguenots set sail from the Netherlands to the Dutch East India Company post at the Cape of Good Hope. The largest portion of the Huguenots to settle in the
Cape arrived between 1688 and 1689 in seven ships as part of the organised migration, but quite a few arrived as late as 1700; thereafter, the numbers declined
and only small groups arrived at a time.
</item 8>

<item 9>
Huguenots
Other evidence of the Walloons and Huguenots in Canterbury includes a block of houses in Turnagain Lane, where weavers' windows survive on the top floor, as
many Huguenots worked as weavers. The Weavers, a half-timbered house by the river, was the site of a weaving school from the late 16th century to about 1830.
(It has been adapted as a restaurant—see illustration above. The house derives its name from a weaving school which was moved there in the last years of the
19th century, reviving an earlier use.) Others refugees practised the variety of occupations necessary to sustain the community as distinct from the indigenous
population. Such economic separation was the condition of the refugees' initial acceptance in the City. They also settled elsewhere in Kent, particularly
Sandwich, Faversham and Maidstone—towns in which there used to be refugee churches.
</item 9>

<item 10>
Huguenots
The ties between Huguenots and the Dutch Republic's military and political leadership, the House of Orange-Nassau, which existed since the early days of the
Dutch Revolt, helped support the many early settlements of Huguenots in the Dutch Republic's colonies. They settled at the Cape of Good Hope in South Africa and
New Netherland in North America.
</item 10>
=== END ITEM id=bc8dff91291b36a4 ===

=== ITEM id=2b2e936604246750 ===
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
Balestrand
The mayor "(ordførar)" of a municipality in Norway is a representative of the majority party of the municipal council who is elected to lead the council. Harald
Offerdal of the Labour Party was elected mayor of Balestrand for the 2011–2015 term and re-elected to the 2015-2019 term.
</item 1>

<item 2>
Burning Heart Records
Burning Heart Records is an independent record label formed in 1993 in Fagersta, Sweden and currently based in Örebro. It has a close affiliation with
Californian label Epitaph Records, who own the rights to distribute Burning Heart's output in North America. It also started a German office in Berlin in the
end of 2003.
</item 2>

<item 3>
Santa Monica, California
Santa Monica has a bike action plan and recently launched a Bicycle sharing system in November 2015. The city is traversed by the Marvin Braude Bike Trail.
Santa Monica has received the Bicycle Friendly Community Award (Bronze in 2009, Silver in 2013) by the League of American Bicyclists. Local bicycle advocacy
organizations include Santa Monica Spoke, a local chapter of the Los Angeles County Bicycle Coalition. Santa Monica is thought to be one of the leaders for
bicycle infrastructure and programming in Los Angeles County.[citation needed]
</item 3>

<item 4>
Stockholm Mean Machines
Stockholm Mean Machines is the oldest and most successful football club in Sweden. The club was established in 1972, the same year the sport was introduced in
the country. They started playing in the Stockholm suburb of Danderyd. The ambition of the Stockholm Mean Machines has always been to be the premier team in
Sweden and in Europe, the men's team leads the nation in seasons played in the premier league in Sweden (Superserien) and its 11 national championships is also
most of any team. The ladies team is the reigning national champions. The club is also represented in all youth leagues (U11, U13, U15, U17 and U19).
</item 4>

<item 5>
Nobel Prize in Literature
The Nobel Prize in Literature (Swedish: Nobelpriset i litteratur) is a Swedish literature prize that is awarded annually, since 1901, to an author from any
country who has, in the words of the will of Swedish industrialist Alfred Nobel, produced ``in the field of literature the most outstanding work in an ideal
direction ''(original Swedish:`` den som inom litteraturen har producerat det mest framstående verket i en idealisk riktning''). Though individual works are
sometimes cited as being particularly noteworthy, the award is based on an author's body of work as a whole. The Swedish Academy decides who, if anyone, will
receive the prize. The academy announces the name of the laureate in early October. It is one of the five Nobel Prizes established by the will of Alfred Nobel
in 1895. It will not be awarded in 2018, but two names will be awarded in 2019.
</item 5>

<item 6>
Kanthaugen Freestyle Arena
Venue planning started after Lillehammer was awarded the Olympics in 1988. In the bid, Kanthaugen had been envisaged as the site of the sliding center. In 1989,
the Lillehammer Olympic Organizing Committee (LOOC) proposed that the ski jumping hill and ski stadium instead be located there. Placing venues at Kanthaugen
was controversial, as it would result in permanent encroachments in the one of the town's main recreational areas. Ultimately, only the freestyle arena and ski
jump were placed at Kanthaugen, with the ski stadium placed further away from town. Kanthaugen Freestyle Arena was along with Lysgårdsbakken designed by Økaw
Arkitekter. The area development plan was passed in August 1991. The responsibility for construction originally rested on Lillehammer Municipality, but LOOC
took over responsibility in November 1991. The decision to include aerials in the Olympic program was made in October 1992.
</item 6>

<item 7>
Vancouver Community Library
The Vancouver Community Library is a library in Vancouver, Washington, in the United States. Part of the Fort Vancouver Regional Library District, the
83,000-square-foot library is the second largest in the Portland metropolitan area, second to the Central Library in Portland, Oregon. The library's grand
opening was held on July 17, 2011. It is a LEED Gold Certified building.
</item 7>

<item 8>
Lisa Ekdahl (album)
Lisa Ekdahl is a 1994 Lisa Ekdahl studio album. For the album, she was awarded a Grammis Award in the "album of the year" category.
</item 8>

<item 9>
Råslätts IP
Råslätts IP is a sports ground in Råslätt in Jönköping, Sweden. It is mostly used for bandy, soccer and track and field athletics, and serves as home ground for
Jönköping Bandy IF's bandy team and Råslätts SK's soccer team. The artificial ice rink was opened on 15 January 1988. There are plans to build a multi arena
with an indoor bandy venue, originally thought to have been completed by 2009.
</item 9>

<item 10>
Rebelle Records
Rebelle Records AB is a record label founded by Björn Afzelius in 1988. The name is a convergence of his two daughters' names "Rebecca" and "Isabelle". The
company, which holds the rights to all of Afzelius music is now located in Snekkersten, Denmark.
</item 10>
=== END ITEM id=2b2e936604246750 ===

=== ITEM id=f7f5613bda6d9ec9 ===
Gold sentences and facts:
Sentence 0: South Central Coast (Vietnamese: Duyên hải Nam Trung Bộ) is one of the regions of Vietnam. It consists of the independent municipality of Đà Nẵng and seven other provinces. The two southern provinces Ninh Thuận and Bình Thuận are sometimes seen as part of the Southeast region.The Paracel Islands (Hoàng Sa District), and Spratly Islands (Trường Sa District), are also part of this region.
  Fact 0.0: South Central Coast (Vietnamese: Duyên hải Nam Trung Bộ) is one of the regions of Vietnam.
  Fact 0.1: South Central Coast consists of the independent municipality of Đà Nẵng and seven other provinces.
  Fact 0.2: The two southern provinces, Ninh Thuận and Bình Thuận, are sometimes seen as part of the Southeast region.
  Fact 0.3: The Paracel Islands (Hoàng Sa District) are part of South Central Coast.
  Fact 0.4: The Spratly Islands (Trường Sa District) are part of South Central Coast.
Sentence 1: Bon "John" Phan (born October 10, 1974 in Da Nang, Vietnam) is a Vietnamese-American professional poker player based in Stockton, California who is a two time World Series of Poker bracelet winner and is a winner and four time final tablist of World Poker Tour Championships.
  Fact 1.0: Bon "John" Phan was born on October 10, 1974, in Da Nang, Vietnam.
  Fact 1.1: Bon "John" Phan is a Vietnamese-American professional poker player.
  Fact 1.2: Bon "John" Phan is based in Stockton, California.
  Fact 1.3: Bon "John" Phan is a two-time World Series of Poker bracelet winner.
  Fact 1.4: Bon "John" Phan is a winner of World Poker Tour Championships.
  Fact 1.5: Bon "John" Phan is a four-time final tablist of World Poker Tour Championships.
Sentence 2: Sa Thầy is a rural district of Kon Tum Province in the Central Highlands region of Vietnam. This is a very mountainous district, with many hydro electric dam projects located along the major rivers. The district has one of the lowest population densities in Vietnam. As of 2003 the district had a population of 29,605. The district covers an area of 2,412 km². The district capital lies at Sa Thầy.
  Fact 2.0: Sa Thầy is a rural district of Kon Tum Province in the Central Highlands region of Vietnam.
  Fact 2.1: Sa Thầy is a very mountainous district, with many hydroelectric dam projects located along the major rivers.
  Fact 2.2: Sa Thầy has one of the lowest population densities in Vietnam.
  Fact 2.3: As of 2003, the Sa Thầy district had a population of 29,605.
  Fact 2.4: The Sa Thầy district covers an area of 2,412 km².
  Fact 2.5: The district capital of Sa Thầy lies at Sa Thầy.

Retrieved items:
<item 1>
South Central Coast
South Central Coast (Vietnamese: Duyên hải Nam Trung Bộ) is one of the regions of Vietnam. It consists of the independent municipality of Đà Nẵng and seven
other provinces. The two southern provinces Ninh Thuận and Bình Thuận are sometimes seen as part of the Southeast region.The Paracel Islands (Hoàng Sa
District), and Spratly Islands (Trường Sa District), are also part of this region.
</item 1>

<item 2>
Cả River
The Cả River (Laotian: Nam Khan, Vietnamese: Sông Cả or better known as sông Lam or Lam River wikt:蓝) is a river in mainland Southeast Asia. It originates in
the Loi Mountains of Laos, crossing Laos's Xiangkhouang Province, Vietnam's Nghệ An and Hà Tĩnh provinces and empties into the Gulf of Tonkin, on the North
Central Coast of Vietnam, after a 512 km journey. The Cả River zone is classified as 300 km by the Vietnam Geographical Survey. The Bến Thủy bridge, crossing
into Bến Thủy, Vinh, crosses the Cả River on its Cửa Hội estuary.
</item 2>

<item 3>
Sa Thầy District
Sa Thầy is a rural district of Kon Tum Province in the Central Highlands region of Vietnam. This is a very mountainous district, with many hydro electric dam
projects located along the major rivers. The district has one of the lowest population densities in Vietnam. As of 2003 the district had a population of 29,605.
The district covers an area of 2,412 km². The district capital lies at Sa Thầy.
</item 3>

<item 4>
John Phan
Bon "John" Phan (born October 10, 1974 in Da Nang, Vietnam) is a Vietnamese-American professional poker player based in Stockton, California who is a two time
World Series of Poker bracelet winner and is a winner and four time final tablist of World Poker Tour Championships.
</item 4>

<item 5>
Lâm Thao District
Lâm Thao is a rural district of Phú Thọ Province in the Northeast region of Vietnam. As of 2003 the district had a population of 106,610. The district covers an
area of 115 km². The district capital lies at Lâm Thao.
</item 5>

<item 6>
Northeast (Vietnam)
The northern part junction with Vietnam-China border are the plateau (highland) turns from west to east are: Bắc Hà, Quản Bạ, Đồng Văn. Two first plateau has an
average elevation of 1000-1200m. Đồng Văn Plateau is 1600m. River and stream flowing through the plateau created a long and deep canyons. There are also some
small plain, which is Thất Khê, Lạng Sơn, Lộc Bình, Cao Bằng.
</item 6>

<item 7>
History of Vietnam
In 207 BC, Qin warlord Triệu Đà (pinyin: Zhao Tuo) established his own independent kingdom in present - day Guangdong / Guangxi area. He proclaimed his new
kingdom as Nam Việt (pinyin: Nanyue), starting the Triệu dynasty. Triệu Đà later appointed himself a commandant of central Guangdong, closing the borders and
conquering neighboring districts and titled himself ``King of Nam Viet ''In 179 BC, he defeated King An Dương Vương and annexed Âu Lạc.
</item 7>

<item 8>
An Phú District
An Phú is a district of An Giang Province in the Mekong Delta region of Vietnam on the border with Cambodia. An Phú juts out at the western edge of Vietnam into
Cambodia. As of 2003 the district had a population of 178,613. The district covers an area of 226 km². The district capital lies at An Phú town.
</item 8>

<item 9>
Kon Tum Province
Kon Tum Province lies in the Central Highlands region of Vietnam and shares borders with Laos and Cambodia. It has an area of 9,934 square km and a population
of approximately 530,000. The economy is primarily agricultural.
</item 9>

<item 10>
Lâm Đồng Province
Lâm Đồng () is a province located in the Central Highlands () region of Vietnam. Its capital is Da Lat. Lâm Đồng borders Khánh Hòa Province and Ninh Thuận
Province to the east, Đồng Nai Province to the southwest, Bình Thuận Province to the southeast, Đắk Lắk Province to the north, and Đắk Nông Province to the
northwest. It is the only Central Highlands province which does not share its western border with Cambodia.
</item 10>
=== END ITEM id=f7f5613bda6d9ec9 ===

=== ITEM id=b2084d26d1f57233 ===
Gold sentences and facts:
Sentence 0: A Jucy Lucy (sic) or Juicy Lucy is a cheeseburger that has the cheese inside the meat patty instead of on top, resulting in a melted core of cheese within the patty. Two bars in Minneapolis claim to be the inventor of the burger, though other bars and restaurants have created their own interpretations on the style.
  Fact 0.0: A Jucy Lucy (sic), also spelled Juicy Lucy, is a cheeseburger.
  Fact 0.1: A Jucy Lucy has the cheese inside the meat patty instead of on top.
  Fact 0.2: A Jucy Lucy results in a melted core of cheese within the patty.
  Fact 0.3: Two bars in Minneapolis claim to be the inventor of the burger.
  Fact 0.4: Other bars and restaurants have created their own interpretations of the Jucy Lucy style.
Sentence 1: The Mississippi River is the chief river of the second - largest drainage system on the North American continent, second only to the Hudson Bay drainage system. Flowing entirely in the United States (although its drainage basin reaches into Canada), it rises in northern Minnesota and meanders slowly southwards for 2,320 miles (3,730 km) to the Mississippi River Delta at the Gulf of Mexico. With its many tributaries, the Mississippi's watershed drains all or parts of 31 U.S. states and 2 Canadian provinces between the Rocky and Appalachian Mountains. The Mississippi ranks as the fourth - longest and fifteenth - largest river in the world by discharge. The river either borders or passes through the states of Minnesota, Wisconsin, Iowa, Illinois, Missouri, Kentucky, Tennessee, Arkansas, Mississippi, and Louisiana.
  Fact 1.0: The Mississippi River is the chief river of the second-largest drainage system on the North American continent.
  Fact 1.1: The Mississippi River's drainage system is second only to the Hudson Bay drainage system.
  Fact 1.2: The Mississippi River flows entirely in the United States.
  Fact 1.3: The Mississippi River's drainage basin reaches into Canada.
  Fact 1.4: The Mississippi River rises in northern Minnesota.
  Fact 1.5: The Mississippi River meanders slowly southwards for 2,320 miles (3,730 km) to the Mississippi River Delta at the Gulf of Mexico.
  Fact 1.6: The Mississippi River's watershed drains all or parts of 31 U.S. states.
  Fact 1.7: The Mississippi River's watershed drains all or parts of 2 Canadian provinces.
  Fact 1.8: The Mississippi River's watershed lies between the Rocky and Appalachian Mountains.
  Fact 1.9: The Mississippi River ranks as the fourth-longest river in the world.
  Fact 1.10: The Mississippi River ranks as the fifteenth-largest river in the world by discharge.
  Fact 1.11: The Mississippi River borders or passes through the states of Minnesota, Wisconsin, Iowa, Illinois, Missouri, Kentucky, Tennessee, Arkansas, Mississippi, and Louisiana.
Sentence 2: Minneapolis lies on both banks of the Mississippi River, just north of the river's confluence with the Minnesota River, and adjoins Saint Paul, the state's capital. The city is abundantly rich in water, with 13 lakes, wetlands, the Mississippi River, creeks and waterfalls; many connected by parkways in the Chain of Lakes and the Grand Rounds National Scenic Byway. It was once the world's flour milling capital and a hub for timber. The city and surrounding region is the primary business center between Chicago and Seattle. As of 2018, Minneapolis was home to 6 Fortune 500 companies, and the Twin Cities were the fifth-largest hub of major corporate headquarters in the United States. As an integral link to the global economy, Minneapolis is categorized as a global city.
  Fact 2.0: Minneapolis lies on both banks of the Mississippi River.
  Fact 2.1: Minneapolis lies just north of the confluence of the Mississippi River with the Minnesota River.
  Fact 2.2: Minneapolis adjoins Saint Paul, the state's capital.
  Fact 2.3: Minneapolis is abundantly rich in water.
  Fact 2.4: Minneapolis has 13 lakes.
  Fact 2.5: Minneapolis has wetlands, the Mississippi River, creeks and waterfalls.
  Fact 2.6: Many of Minneapolis's water features are connected by parkways in the Chain of Lakes and the Grand Rounds National Scenic Byway.
  Fact 2.7: Minneapolis was once the world's flour milling capital.
  Fact 2.8: Minneapolis was once a hub for timber.
  Fact 2.9: The city of Minneapolis and its surrounding region is the primary business center between Chicago and Seattle.
  Fact 2.10: As of 2018, Minneapolis was home to 6 Fortune 500 companies.
  Fact 2.11: As of 2018, the Twin Cities were the fifth-largest hub of major corporate headquarters in the United States.
  Fact 2.12: Minneapolis is an integral link to the global economy.
  Fact 2.13: Minneapolis is categorized as a global city.

Retrieved items:
<item 1>
Rhine
The flow of cold, gray mountain water continues for some distance into the lake. The cold water flows near the surface and at first doesn't mix with the warmer,
green waters of Upper Lake. But then, at the so-called Rheinbrech, the Rhine water abruptly falls into the depths because of the greater density of cold water.
The flow reappears on the surface at the northern (German) shore of the lake, off the island of Lindau. The water then follows the northern shore until Hagnau
am Bodensee. A small fraction of the flow is diverted off the island of Mainau into Lake Überlingen. Most of the water flows via the Constance hopper into the
Rheinrinne ("Rhine Gutter") and Seerhein. Depending on the water level, this flow of the Rhine water is clearly visible along the entire length of the lake.
</item 1>

<item 2>
Pambula River
Pambula River rises in timbered highlands near the locality of Lochiel and flows generally east, flowing through Pambula Lake, before reaching its mouth into
the Tasman Sea of the South Pacific Ocean near the locality of Pambula Beach. The river descends over its course.
</item 2>

<item 3>
I Love Lucy
Lucy is usually found with her sidekick and best friend Ethel Mertz. A former model from Albuquerque, New Mexico, Ethel tries to relive her glory days in
vaudeville. Ricky is more inclined to include Ethel in performances at his nightclub because, unlike Lucy, she can actually sing and dance rather well.
</item 3>

<item 4>
Tomaga River
Tomaga River rises about northeast of Mogo Hill and flows generally southwest and then southeast, joined by one minor tributary, before reaching its mouth at
the Tasman Sea of the South Pacific Ocean at Mossy Point. The river descends over its course.
</item 4>

<item 5>
Columbia River
The Columbia River is the largest river in the Pacific Northwest region of North America. The river rises in the Rocky Mountains of British Columbia, Canada. It
flows northwest and then south into the US state of Washington, then turns west to form most of the border between Washington and the state of Oregon before
emptying into the Pacific Ocean. The river is long, and its largest tributary is the Snake River. Its drainage basin is roughly the size of France and extends
into seven US states and a Canadian province. The fourth-largest river in the United States by volume, the Columbia has the greatest flow of any North American
river entering the Pacific.
</item 5>

<item 6>
Jucy Lucy
A Jucy Lucy (sic) or Juicy Lucy is a cheeseburger that has the cheese inside the meat patty instead of on top, resulting in a melted core of cheese within the
patty. Two bars in Minneapolis claim to be the inventor of the burger, though other bars and restaurants have created their own interpretations on the style.
</item 6>

<item 7>
Columbia River
The Columbia River is the largest river in the Pacific Northwest region of North America. The river rises in the Rocky Mountains of British Columbia, Canada. It
flows northwest and then south into the US state of Washington, then turns west to form most of the border between Washington and the state of Oregon before
emptying into the Pacific Ocean. The river is 1,243 miles (2,000 km) long, and its largest tributary is the Snake River. Its drainage basin is roughly the size
of France and extends into seven US states and a Canadian province. The fourth - largest river in the United States by volume, the Columbia has the greatest
flow of any North American river entering the Pacific.
</item 7>

<item 8>
Niagara Falls
The peak flow over Horseshoe Falls was recorded at 225,000 cubic feet (6,400 m) per second. The average annual flow rate is 85,000 cubic feet (2,400 m) per
second. Since the flow is a direct function of the Lake Erie water elevation, it typically peaks in late spring or early summer. During the summer months, at
least 100,000 cubic feet (2,800 m) per second of water traverses the falls, some 90% of which goes over the Horseshoe Falls, while the balance is diverted to
hydroelectric facilities. This is accomplished by employing a weir -- the International Control Dam -- with movable gates upstream from the Horseshoe Falls. The
falls' flow is further halved at night, and, during the low tourist season in the winter, remains a minimum of 50,000 cubic feet (1,400 m) per second. Water
diversion is regulated by the 1950 Niagara Treaty and is administered by the International Niagara Board of Control (IJC).
</item 8>

<item 9>
Blaxland Creek
Blaxland Creek rises in the western suburbs of Sydney, about east south-east of and flows generally north by east, and then north-east by east before reaching
its confluence with South Creek, in the suburb of . The creek has a course of approximately .
</item 9>

<item 10>
Clearwater River (Quebec)
The Clearwater River (in French: Rivière à l'Eau Claire) is a river flowing on the east shore of Lake Guillaume-Delisle (formerly designated "Richmond Gulf"),
which empties into the Hudson Bay. The "Clearwater River" is located in Nunavik, in the west of the Labrador peninsula, in the administrative region of
Nord-du-Québec, in Quebec, in Canada. This river drains Clearwater Lake into Lac Guillaume-Delisle.
</item 10>
=== END ITEM id=b2084d26d1f57233 ===

=== ITEM id=f4fe5431ca34110f ===
Gold sentences and facts:
Sentence 0: Blessed John the Hairy (, also known as John the Merciful of Rostov) was a holy fool (Yurodivy), of the Russian Orthodox Church in the second half of the 16th century. He endured a great many trials in his lifetime. "He did not have a permanent shelter, and at times took his rest at the house of his spiritual Father, a priest at the church of the All-Holy, or with one of the aged widows."
  Fact 0.0: Blessed John the Hairy, also known as John the Merciful of Rostov, was a holy fool (Yurodivy) of the Russian Orthodox Church.
  Fact 0.1: Blessed John the Hairy was a holy fool in the second half of the 16th century.
  Fact 0.2: Blessed John the Hairy endured a great many trials in his lifetime.
  Fact 0.3: Blessed John the Hairy did not have a permanent shelter.
  Fact 0.4: At times Blessed John the Hairy took his rest at the house of his spiritual Father, a priest at the church of the All-Holy.
  Fact 0.5: At times Blessed John the Hairy took his rest with one of the aged widows.
Sentence 1: Rostov () is a town in Yaroslavl Oblast, Russia, one of the oldest in the country and a tourist center of the Golden Ring. It is located on the shores of Lake Nero, northeast of Moscow. Population:
  Fact 1.0: Rostov is a town in Yaroslavl Oblast, Russia.
  Fact 1.1: Rostov is one of the oldest towns in Russia.
  Fact 1.2: Rostov is a tourist center of the Golden Ring.
  Fact 1.3: Rostov is located on the shores of Lake Nero.
  Fact 1.4: Rostov is located northeast of Moscow.

Retrieved items:
<item 1>
John, King of England
The character of John's relationship with his second wife, Isabella of Angoulême, is unclear. John married Isabella whilst she was relatively young – her exact
date of birth is uncertain, and estimates place her between at most 15 and more probably towards nine years old at the time of her marriage.[nb 15] Even by the
standards of the time, Isabella was married whilst very young. John did not provide a great deal of money for his wife's household and did not pass on much of
the revenue from her lands, to the extent that historian Nicholas Vincent has described him as being "downright mean" towards Isabella. Vincent concluded that
the marriage was not a particularly "amicable" one. Other aspects of their marriage suggest a closer, more positive relationship. Chroniclers recorded that John
had a "mad infatuation" with Isabella, and certainly John had conjugal relationships with Isabella between at least 1207 and 1215; they had five children. In
contrast to Vincent, historian William Chester Jordan concludes that the pair were a "companionable couple" who had a successful marriage by the standards of
the day.
</item 1>

<item 2>
Hertfordshire
Hertfordshire is the county immediately north of London and is part of the East of England region, a mainly statistical unit. A significant minority of the
population across all districts are City of London commuters. To the east is Essex, to the west is Buckinghamshire and to the north are Bedfordshire and
Cambridgeshire.
</item 2>

<item 3>
Hobcaw Barony
Hobcaw Barony is a tract on a peninsula called Waccamaw Neck between the Winyah Bay and the Atlantic Ocean in Georgetown County, South Carolina. Much of Hobcaw
Barony is south of US Highway 17. The land was purchased by the investor, philanthropist, presidential advisor, and South Carolina native Bernard M. Baruch
between 1905 and 1907 for a winter hunting retreat. Later, his eldest child, Belle W. Baruch, began purchasing the property from her father beginning in 1936.
By 1956, Belle owned Hobcaw Barony entirely. Upon her death in 1964, the property was transferred to the Belle W. Baruch Foundation for a nature and research
preserve. The property includes more than 37 historic buildings and structures representative of the eras of both 18th & 19th century rice cultivation and 20th
century winter retreats. Hobcaw Barony was named to the National Register of Historic Places on November 2, 1994.
</item 3>

<item 4>
John the Hairy
Blessed John the Hairy (, also known as John the Merciful of Rostov) was a holy fool (Yurodivy), of the Russian Orthodox Church in the second half of the 16th
century. He endured a great many trials in his lifetime. "He did not have a permanent shelter, and at times took his rest at the house of his spiritual Father,
a priest at the church of the All-Holy, or with one of the aged widows."
</item 4>

<item 5>
John, King of England
John remained Lord of Ireland throughout his reign. He drew on the country for resources to fight his war with Philip on the continent. Conflict continued in
Ireland between the Anglo-Norman settlers and the indigenous Irish chieftains, with John manipulating both groups to expand his wealth and power in the country.
During Richard's rule, John had successfully increased the size of his lands in Ireland, and he continued this policy as king. In 1210 the king crossed into
Ireland with a large army to crush a rebellion by the Anglo-Norman lords; he reasserted his control of the country and used a new charter to order compliance
with English laws and customs in Ireland. John stopped short of trying to actively enforce this charter on the native Irish kingdoms, but historian David
Carpenter suspects that he might have done so, had the baronial conflict in England not intervened. Simmering tensions remained with the native Irish leaders
even after John left for England.
</item 5>

<item 6>
Abraham A. Haring House
Abraham A. Haring House is located in Rockleigh, Bergen County, New Jersey, United States. The house was built in 1758 and was added to the National Register of
Historic Places on January 10, 1983.
</item 6>

<item 7>
Hammertown, Ontario
Hammertown is a community located in the township of King, in Ontario, Canada, near the intersection of the 12th concession and 17th sideroad. It was once a
small hamlet which had a general store, blacksmith shop, a schoolhouse, and a post office. People who live in Hammertown provision most of their goods and
services from Nobleton, Bolton or Schomberg.
</item 7>

<item 8>
John, King of England
Henry II wanted to secure the southern borders of Aquitaine and decided to betroth his youngest son to Alais, the daughter and heiress of Humbert III of Savoy.
As part of this agreement John was promised the future inheritance of Savoy, Piedmont, Maurienne, and the other possessions of Count Humbert. For his part in
the potential marriage alliance, Henry II transferred the castles of Chinon, Loudun and Mirebeau into John's name; as John was only five years old his father
would continue to control them for practical purposes. Henry the Young King was unimpressed by this; although he had yet to be granted control of any castles in
his new kingdom, these were effectively his future property and had been given away without consultation. Alais made the trip over the Alps and joined Henry
II's court, but she died before marrying John, which left the prince once again without an inheritance.
</item 8>

<item 9>
John, King of England
The new peace would only last for two years; war recommenced in the aftermath of John's decision in August 1200 to marry Isabella of Angoulême. In order to
remarry, John first needed to abandon Isabel, Countess of Gloucester, his first wife; John accomplished this by arguing that he had failed to get the necessary
papal permission to marry Isabel in the first place – as a cousin, John could not have legally wed her without this. It remains unclear why John chose to marry
Isabella of Angoulême. Contemporary chroniclers argued that John had fallen deeply in love with Isabella, and John may have been motivated by desire for an
apparently beautiful, if rather young, girl. On the other hand, the Angoumois lands that came with Isabella were strategically vital to John: by marrying
Isabella, John was acquiring a key land route between Poitou and Gascony, which significantly strengthened his grip on Aquitaine.[nb 5]
</item 9>

<item 10>
John Trumbull Birthplace
The John Trumbull Birthplace, also known as the Governor Jonathan Trumbull House, is a historic house museum on the Lebanon Green in Lebanon, Connecticut. Built
in 1735 by Joseph Trumbull as a wedding present for his son Jonathan (1710-1785), the house was a center of political and military strategy during the American
Revolutionary War, when Jonathan Trumbull was Governor of Connecticut. It was also the birthplace of John Trumbull (1756-1843), an artist known for his
depictions of the war and its people. The house was designated a National Historic Landmark in 1965.
</item 10>
=== END ITEM id=f4fe5431ca34110f ===
