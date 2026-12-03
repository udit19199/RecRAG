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

=== ITEM id=e9bf0dac338a0556 ===
Gold sentences and facts:
Sentence 0: In the early years, many Huguenots also settled in the area of present-day Charleston, South Carolina. In 1685, Rev. Elie Prioleau from the town of Pons in France, was among the first to settle there. He became pastor of the first Huguenot church in North America in that city. After the Revocation of the Edict of Nantes in 1685, several Huguenot families of Norman and Carolingian nobility and descent, including Edmund Bohun of Suffolk England from the Humphrey de Bohun line of French royalty descended from Charlemagne, Jean Postell of Dieppe France, Alexander Pepin, Antoine Poitevin of Orsement France, and Jacques de Bordeaux of Grenoble, immigrated to the Charleston Orange district. They were very successful at marriage and property speculation. After petitioning the British Crown in 1697 for the right to own land in the Baronies, they prospered as slave owners on the Cooper, Ashepoo, Ashley and Santee River plantations they purchased from the British Landgrave Edmund Bellinger. Some of their descendants moved into the Deep South and Texas, where they developed new plantations.
  Fact 0.0: In the early years, many Huguenots settled in the area of present-day Charleston, South Carolina.
  Fact 0.1: In 1685, Rev. Elie Prioleau from the town of Pons in France was among the first to settle in Charleston.
  Fact 0.2: Rev. Elie Prioleau became pastor of the first Huguenot church in North America, in Charleston.
  Fact 0.3: After the Revocation of the Edict of Nantes in 1685, several Huguenot families immigrated to the Charleston Orange district.
  Fact 0.4: The Huguenot families were of Norman and Carolingian nobility and descent.
  Fact 0.5: The Huguenot families included Edmund Bohun of Suffolk England, from the Humphrey de Bohun line of French royalty descended from Charlemagne.
  Fact 0.6: The Huguenot families included Jean Postell of Dieppe France.
  Fact 0.7: The Huguenot families included Alexander Pepin.
  Fact 0.8: The Huguenot families included Antoine Poitevin of Orsement France.
  Fact 0.9: The Huguenot families included Jacques de Bordeaux of Grenoble.
  Fact 0.10: The Huguenot families were very successful at marriage and property speculation.
  Fact 0.11: After petitioning the British Crown in 1697 for the right to own land in the Baronies, the Huguenot families prospered as slave owners.
  Fact 0.12: The Huguenot families owned plantations on the Cooper, Ashepoo, Ashley and Santee Rivers.
  Fact 0.13: The Huguenot families purchased those plantations from the British Landgrave Edmund Bellinger.
  Fact 0.14: Some descendants of the Huguenot families moved into the Deep South and Texas.
  Fact 0.15: The descendants who moved to the Deep South and Texas developed new plantations there.
Sentence 1: The film was shot entirely on location in South Carolina, including Charleston, Rock Hill -- for many of the battle scenes, and Lowrys -- for the farm of Benjamin Martin, as well as nearby Fort Lawn. Other scenes were filmed at Mansfield Plantation, an antebellum rice plantation in Georgetown, Middleton Place in Charleston, South Carolina, at the Cistern Yard on the campus of College of Charleston, and Hightower Hall and Homestead House at Brattonsville, South Carolina, along with the grounds of the Brattonsville Plantation in McConnells, South Carolina. Producer Mark Gordon said the production team ``tried their best to be as authentic as possible ''because`` the backdrop was serious history,'' giving attention to details in period dress. Producer Dean Devlin and the film's costume designers examined actual Revolutionary War uniforms at the Smithsonian Institution prior to shooting.
  Fact 1.0: The film was shot entirely on location in South Carolina.
  Fact 1.1: The film was shot at Charleston and Rock Hill, the latter for many of the battle scenes.
  Fact 1.2: The film was shot at Lowrys, for the farm of Benjamin Martin, and at nearby Fort Lawn.
  Fact 1.3: Other scenes were filmed at Mansfield Plantation, an antebellum rice plantation in Georgetown.
  Fact 1.4: Other scenes were filmed at Middleton Place in Charleston, South Carolina.
  Fact 1.5: Other scenes were filmed at the Cistern Yard on the campus of College of Charleston.
  Fact 1.6: Other scenes were filmed at Hightower Hall and Homestead House at Brattonsville, South Carolina.
  Fact 1.7: Other scenes were filmed along the grounds of the Brattonsville Plantation in McConnells, South Carolina.
  Fact 1.8: Producer Mark Gordon said the production team tried their best to be as authentic as possible because the backdrop was serious history.
  Fact 1.9: Producer Mark Gordon said the production team gave attention to details in period dress.
  Fact 1.10: Producer Dean Devlin and the film's costume designers examined actual Revolutionary War uniforms at the Smithsonian Institution prior to shooting.

Retrieved items:
<item 1>
Hobcaw Barony
Hobcaw Barony is a tract on a peninsula called Waccamaw Neck between the Winyah Bay and the Atlantic Ocean in Georgetown County, South Carolina. Much of Hobcaw
Barony is south of US Highway 17. The land was purchased by the investor, philanthropist, presidential advisor, and South Carolina native Bernard M. Baruch
between 1905 and 1907 for a winter hunting retreat. Later, his eldest child, Belle W. Baruch, began purchasing the property from her father beginning in 1936.
By 1956, Belle owned Hobcaw Barony entirely. Upon her death in 1964, the property was transferred to the Belle W. Baruch Foundation for a nature and research
preserve. The property includes more than 37 historic buildings and structures representative of the eras of both 18th & 19th century rice cultivation and 20th
century winter retreats. Hobcaw Barony was named to the National Register of Historic Places on November 2, 1994.
</item 1>

<item 2>
Pension Mimosas
1924. Louise Noblet keeps a small hotel, the Pension Mimosas, on the Côte d'Azur in the south of France, with her husband Gaston who is also a supervisor in
local casino. Many of their clientele are luckless gamblers hoping for success in the local casino. Childless themselves, Louise and Gaston have been bringing
up the young Pierre while his father serves a prison sentence, but they are dismayed when the father is released early and comes to take back his son.
</item 2>

<item 3>
Williamsburg: the Story of a Patriot
Williamsburg: the Story of a Patriot, often called The Patriot, is an orientation film produced by Paramount Pictures and the Colonial Williamsburg Foundation
in 1957. It has the distinction of being the longest-running motion picture in history, having been shown continually in the Colonial Williamsburg Visitor
Center for over five decades. On September 20, 2002, it was seen by the 30 millionth viewer.
</item 3>

<item 4>
Huguenots
The ties between Huguenots and the Dutch Republic's military and political leadership, the House of Orange-Nassau, which existed since the early days of the
Dutch Revolt, helped support the many early settlements of Huguenots in the Dutch Republic's colonies. They settled at the Cape of Good Hope in South Africa and
New Netherland in North America.
</item 4>

<item 5>
Constitutional Convention (United States)
Outside the Convention in Philadelphia, there was a national convening of the Society of the Cincinnati. Washington was said to be embarrassed. The 1776 ``old
republican ''delegates like Elbridge Gerry (MA) found anything military or hereditary anathema. The Presbyterian Synod of Philadelphia and New York convention
was meeting to redefine its Confession, dropping the faith requirement for civil authority to prohibit false worship. Protestant Episcopalian Washington
attended a Roman Catholic Mass and dinner. Revolution veteran Jonas Phillips, of the Mikveh Israel Synagogue, petitioned the Convention to avoid a national oath
including belief in both Old and New Testaments. Merchants of Providence, Rhode Island, petitioned for consideration, though their Assembly had not sent a
delegation.
</item 5>

<item 6>
New Haven, Connecticut
Previous influxes among ethnic groups have been African-Americans in the postwar era, and Irish, Italian and (to a lesser degree) Slavic peoples in the prewar
period.
</item 6>

<item 7>
Purrysburg, South Carolina
By 1736, there were 100 houses and as many as 450 settlers in the new town. The settlers were primarily French and German speaking Swiss Protestants from
Neuchâtel and Geneva. At its peak the town likely had fewer than 600 residents. But the settlement suffered from disease and an unhealthy atmosphere. The
settlers also had difficulties due to overlapping land grants. Over the next few decades many of them moved on to other towns in South Carolina, or the newly
developing Georgia.
</item 7>

<item 8>
Huguenots
One of the most prominent Huguenot refugees in the Netherlands was Pierre Bayle. He started teaching in Rotterdam, where he finished writing and publishing his
multi-volume masterpiece, Historical and Critical Dictionary. It became one of the 100 foundational texts of the US Library of Congress. Some Huguenot
descendants in the Netherlands may be noted by French family names, although they typically use Dutch given names. Due to the Huguenots' early ties with the
leadership of the Dutch Revolt and their own participation, some of the Dutch patriciate are of part-Huguenot descent. Some Huguenot families have kept alive
various traditions, such as the celebration and feast of their patron Saint Nicolas, similar to the Dutch Sint Nicolaas (Sinterklaas) feast.
</item 8>

<item 9>
Huguenots
Some Huguenots fought in the Low Countries alongside the Dutch against Spain during the first years of the Dutch Revolt (1568–1609). The Dutch Republic rapidly
became a destination for Huguenot exiles. Early ties were already visible in the "Apologie" of William the Silent, condemning the Spanish Inquisition, which was
written by his court minister, the Huguenot Pierre L'Oyseleur, lord of Villiers. Louise de Coligny, daughter of the murdered Huguenot leader Gaspard de Coligny,
married William the Silent, leader of the Dutch (Calvinist) revolt against Spanish (Catholic) rule. As both spoke French in daily life, their court church in
the Prinsenhof in Delft held services in French. The practice has continued to the present day. The Prinsenhof is one of the 14 active Walloon churches of the
Dutch Reformed Church.
</item 9>

<item 10>
The Patriot (2000 film)
The film was shot entirely on location in South Carolina, including Charleston, Rock Hill -- for many of the battle scenes, and Lowrys -- for the farm of
Benjamin Martin, as well as nearby Fort Lawn. Other scenes were filmed at Mansfield Plantation, an antebellum rice plantation in Georgetown, Middleton Place in
Charleston, South Carolina, at the Cistern Yard on the campus of College of Charleston, and Hightower Hall and Homestead House at Brattonsville, South Carolina,
along with the grounds of the Brattonsville Plantation in McConnells, South Carolina. Producer Mark Gordon said the production team ``tried their best to be as
authentic as possible ''because`` the backdrop was serious history,'' giving attention to details in period dress. Producer Dean Devlin and the film's costume
designers examined actual Revolutionary War uniforms at the Smithsonian Institution prior to shooting.
</item 10>

<item 11>
The Saint in New York (film)
The Saint in New York is an American 1938 crime film, directed by Ben Holmes and adapted from Leslie Charteris's novel of the same name by Charles Kaufman and
Mortimer Offner. After a police lieutenant is killed, the New York Police Department enlists gentleman criminal Simon Templar to fight criminal elements in the
city.
</item 11>

<item 12>
Huguenots
Individual Huguenots settled at the Cape of Good Hope from as early as 1671 with the arrival of François Villion (Viljoen). The first Huguenot to arrive at the
Cape of Good Hope was however Maria de la Queillerie, wife of commander Jan van Riebeeck (and daughter of a Walloon church minister), who arrived on 6 April
1652 to establish a settlement at what is today Cape Town. The couple left for the Far East ten years later. On 31 December 1687 the first organised group of
Huguenots set sail from the Netherlands to the Dutch East India Company post at the Cape of Good Hope. The largest portion of the Huguenots to settle in the
Cape arrived between 1688 and 1689 in seven ships as part of the organised migration, but quite a few arrived as late as 1700; thereafter, the numbers declined
and only small groups arrived at a time.
</item 12>

<item 13>
Huguenots
Frederick William, Elector of Brandenburg, invited Huguenots to settle in his realms, and a number of their descendants rose to positions of prominence in
Prussia. Several prominent German military, cultural, and political figures were ethnic Huguenot, including poet Theodor Fontane, General Hermann von François,
the hero of the First World War Battle of Tannenberg, Luftwaffe General and fighter ace Adolf Galland, Luftwaffe flying ace Hans-Joachim Marseille, and famed
U-boat captain Lothar von Arnauld de la Perière. The last Prime Minister of the (East) German Democratic Republic, Lothar de Maizière, is also a descendant of a
Huguenot family, as is the German Federal Minister of the Interior, Thomas de Maizière.
</item 13>

<item 14>
Traitor or Patriot
Traitor or Patriot (Original French-language title: Traître ou Patriote) is a Quebec documentary produced by the National Film Board of Canada (NFB) in 2000. It
is directed by and starring Jacques Godbout. Its style belongs to the Quebec cinéma direct school of filmmaking.
</item 14>

<item 15>
Battle of Bunker Hill
Battle of Bunker Hill Part of the American Revolutionary War Death of General Warren at the Battle of Bunker Hill by John Trumbull Date June 17, 1775 Location
Charlestown, Massachusetts 42 ° 22 ′ 34.9 ''N 71 ° 3 ′ 38.8'' W ﻿ / ﻿ 42.376361 ° N 71.060778 ° W ﻿ / 42.376361; - 71.060778 Coordinates: 42 ° 22 ′ 34.9 ''N 71
° 3 ′ 38.8'' W ﻿ / ﻿ 42.376361 ° N 71.060778 ° W ﻿ / 42.376361; - 71.060778 Result Pyrrhic British victory Territorial changes British capture Charlestown
Peninsula Belligerents United Colonies Connecticut Massachusetts New Hampshire Rhode Island Great Britain Commanders and leaders William Prescott Israel Putnam
Joseph Warren † John Stark William Howe Thomas Gage Sir Robert Pigot James Abercrombie † Henry Clinton Samuel Graves John Pitcairn † Strength ~ 2,400 3,000 +
Casualties and losses 115 killed,
</item 15>

<item 16>
Huguenots
Stadtholder William III of Orange, who later became King of England, emerged as the strongest opponent of king Louis XIV after the French attacked the Dutch
Republic in 1672. William formed the League of Augsburg as a coalition to oppose Louis and the French state. Consequently, many Huguenots considered the wealthy
and Calvinist Dutch Republic, which led the opposition to Louis XIV, as the most attractive country for exile after the revocation of the Edict of Nantes. They
also found many French-speaking Calvinist churches there.
</item 16>

<item 17>
Amsterdam
In the 16th century, the Dutch rebelled against Philip II of Spain and his successors. The main reasons for the uprising were the imposition of new taxes, the
tenth penny, and the religious persecution of Protestants by the newly introduced Inquisition. The revolt escalated into the Eighty Years' War, which ultimately
led to Dutch independence. Strongly pushed by Dutch Revolt leader William the Silent, the Dutch Republic became known for its relative religious tolerance. Jews
from the Iberian Peninsula, Huguenots from France, prosperous merchants and printers from Flanders, and economic and religious refugees from the
Spanish-controlled parts of the Low Countries found safety in Amsterdam. The influx of Flemish printers and the city's intellectual tolerance made Amsterdam a
centre for the European free press.
</item 17>

<item 18>
Saint Barthélemy
Among the notable structures in the town are the three forts built by the Swedes for defense purposes. One of these forts, known as Fort Oscar (formerly Gustav
Adolph), which overlooks the sea is located on the far side of La Pointe. However, the ruins have been replaced by a modern military building which now houses
the local gendarmerie. The other fort known as Fort Karl now presents a very few ruins. The third fort built by the Swedes is the Fort Gustav, which is also
seen in ruins strewn around the weather station and the Light House. The fort built in 1787 over a hill slope has ruins of ramparts, guardhouse, munitions
depot, wood-burning oven and so forth.
</item 18>

<item 19>
Pocahontas (1995 film)
Mel Gibson as John Smith, the love interest of Pocahontas. He is the only settler in Jamestown willing to befriend the natives due to his love for Pocahontas
and acceptance of other cultures. John Pomeroy served as the supervising animator for John Smith.
</item 19>

<item 20>
States of Grace
States of Grace (also known as God's Army 2: States of Grace) is a 2005 drama film directed by Richard Dutcher and starring Lucas Fleischer, Jeffrey Scott
Kelly, and J. J. Boone. It tells the story of two Mormon missionaries in Santa Monica, California. While it features none of the original main characters from
"God's Army", it is set in the same location and has some of the original secondary characters.
</item 20>

<item 21>
Huguenots in South Africa
On 31 December 1687 a group of Huguenots set sail from France as the first of the large scale emigration of Huguenots to the Cape of Good Hope, which took place
during 1688 and 1689. In total some 180 Huguenots from France, and 18 Walloons from the present - day Belgium, eventually settled at the Cape of Good Hope. A
notable example of this is the emigration of Huguenots from La Motte d'Aigues in Provence, France. After this large scale emigration, individual Huguenot
immigrant families arrived at the Cape of Good Hope as late as the first quarter of the 18th century, and the state - subsidised emigration of Huguenots was
stopped in 1706.
</item 21>

<item 22>
The Gallant Lords of Bois-Doré
The Gallant Lords of Bois-Doré ("Les Beaux Messieurs de Bois-Doré") is a 1976 film adaption of the historical novel by George Sand directed by Bernard Borderie.
Along with the films about Angélique it is considered one of the most successful works of this director.
</item 22>

<item 23>
God's House (film)
The film follows Norman H. Gershman, an American photographer as he travels to Albania, a mostly Muslim country, interviewing and photographing families who
rescued Jews during World War II. Along the way Gershman meets Rexhep Hoxha, a Muslim shopkeeper. Rexhep seeks to fulfill a promise made by his father to the
Jewish family they sheltered during Nazi occupation. With Gershman's help, Rexhep embarks on a journey across cultural and religious divides to return a set of
mysterious books written in Hebrew to the original owners. On his quest, Rexhep discovers the unknown story of his father’s astonishing act of bravery and
selflessness.
</item 23>

<item 24>
Huguenots
Other evidence of the Walloons and Huguenots in Canterbury includes a block of houses in Turnagain Lane, where weavers' windows survive on the top floor, as
many Huguenots worked as weavers. The Weavers, a half-timbered house by the river, was the site of a weaving school from the late 16th century to about 1830.
(It has been adapted as a restaurant—see illustration above. The house derives its name from a weaving school which was moved there in the last years of the
19th century, reviving an earlier use.) Others refugees practised the variety of occupations necessary to sustain the community as distinct from the indigenous
population. Such economic separation was the condition of the refugees' initial acceptance in the City. They also settled elsewhere in Kent, particularly
Sandwich, Faversham and Maidstone—towns in which there used to be refugee churches.
</item 24>

<item 25>
Huguenots
Huguenot numbers peaked near an estimated two million by 1562, concentrated mainly in the southern and central parts of France, about one-eighth the number of
French Catholics. As Huguenots gained influence and more openly displayed their faith, Catholic hostility grew, in spite of increasingly liberal political
concessions and edicts of toleration from the French crown. A series of religious conflicts followed, known as the Wars of Religion, fought intermittently from
1562 to 1598. The wars finally ended with the granting of the Edict of Nantes, which granted the Huguenots substantial religious, political and military
autonomy.
</item 25>

<item 26>
Huguenots
Prince Louis de Condé, along with his sons Daniel and Osias,[citation needed] arranged with Count Ludwig von Nassau-Saarbrücken to establish a Huguenot
community in present-day Saarland in 1604. The Count supported mercantilism and welcomed technically skilled immigrants into his lands, regardless of their
religion. The Condés established a thriving glass-making works, which provided wealth to the principality for many years. Other founding families created
enterprises based on textiles and such traditional Huguenot occupations in France. The community and its congregation remain active to this day, with
descendants of many of the founding families still living in the region. Some members of this community emigrated to the United States in the 1890s.
</item 26>

<item 27>
Jean Guiton
Jean Guiton (2 July 1585 – 15 March 1654) was born in La Rochelle, where he followed the occupation of ship-owner. He became a notable Huguenot leader.
</item 27>

<item 28>
History of the Puritans in North America
The Great Migration of Puritans to New England was primarily an exodus of families. Between 1630 and 1640, over 13,000 men, women, and children sailed to
Massachusetts. The religious and political factors behind the Great Migration influenced the demographics of the emigrants. Groups of young men seeking economic
success predominated the Virginia colonies, whereas Puritan ships were laden with ``ordinary ''people, old and young, families as well as individuals. Just a
quarter of the emigrants were in their twenties when they boarded ship in the 1630s, making young adults a minority in New England settlements. The New World
Puritan population was more of a cross section in age of English population than those of other colonies. This meant that the Massachusetts Bay Colony retained
a relatively normal population composition. In the colony of Virginia, the ratio of colonist men to women was 4: 1 in early decades and at least 2: 1 in later
decades, and only limited intermarriage took place with Indian women.
</item 28>

<item 29>
Huguenots
After the revocation of the Edict of Nantes, the Dutch Republic received the largest group of Huguenot refugees, an estimated total of 75,000 to 100,000 people.
Amongst them were 200 clergy. Many came from the region of the Cévennes, for instance, the village of Fraissinet-de-Lozère. This was a huge influx as the entire
population of the Dutch Republic amounted to ca. 2 million at that time. Around 1700, it is estimated that nearly 25% of the Amsterdam population was
Huguenot.[citation needed] In 1705, Amsterdam and the area of West Frisia were the first areas to provide full citizens rights to Huguenot immigrants, followed
by the Dutch Republic in 1715. Huguenots intermarried with Dutch from the outset.
</item 29>

<item 30>
French colonization of the Americas
In 1718, there were only 700 Europeans in Louisiana. The Mississippi Company arranged for ships to bring 800 more, who landed in Louisiana in 1718, doubling the
European population. John Law encouraged Germans, particularly Germans of the Alsatian region who had recently fallen under French rule, and the Swiss to
emigrate.
</item 30>

<item 31>
Huguenots
The first Huguenots to leave France sought freedom from persecution in Switzerland and the Netherlands.[citation needed] A group of Huguenots was part of the
French colonisers who arrived in Brazil in 1555 to found France Antarctique. A couple of ships with around 500 people arrived at the Guanabara Bay, present-day
Rio de Janeiro, and settled in a small island. A fort, named Fort Coligny, was built to protect them from attack from the Portuguese troops and Brazilian Native
Americans. It was an attempt to establish a French colony in South America. The fort was destroyed in 1560 by the Portuguese, who captured part of the
Huguenots. The Portuguese threatened the prisoners with death if they did not convert to Catholicism. The Huguenots of Guanabara, as they are now known,
produced a declaration of faith to express their beliefs to the Portuguese. This was their death sentence. This document, the Guanabara Confession of Faith,
became the first Protestant confession of faith in the whole of the Americas.[citation needed]
</item 31>

<item 32>
The Bronx
Mid-20th century movies set in the Bronx portrayed densely settled, working-class, urban culture. Hollywood films such as From This Day Forward (1946), set in
Highbridge, occasionally delved into Bronx life. Paddy Chayefsky's Academy Award-winning Marty was the most notable examination of working class Bronx life was
also explored by Chayefsky in his 1956 film The Catered Affair, and in the 1993 Robert De Niro/Chazz Palminteri film, A Bronx Tale, Spike Lee's 1999 movie
Summer of Sam, centered in an Italian-American Bronx community, 1994's I Like It Like That that takes place in the predominantly Puerto Rican neighborhood of
the South Bronx, and Doughboys, the story of two Italian-American brothers in danger of losing their bakery thanks to one brother's gambling debts.
</item 32>

<item 33>
Legends of the Fall
Legends of the Fall is a 1994 American epic historical drama film directed by Edward Zwick and starring Brad Pitt, Anthony Hopkins, Aidan Quinn, Julia Ormond
and Henry Thomas. Based on the 1979 novella of the same title by Jim Harrison, the film is about three brothers and their father living in the wilderness and
plains of Montana in the early 20th century and how their lives are affected by nature, history, war and love. The film's time frame spans from World War I
through the Prohibition era, ending with a brief scene set in 1963. The film was nominated for three Academy Awards and won for Best Cinematography (John Toll).
Both the film and book contain occasional Cornish language terms, the Ludlows being a Cornish emigrant family.
</item 33>

<item 34>
French Canadians
The first permanent European settlements in Canada were at Port Royal in 1605 and Quebec City in 1608 as fur trading posts. The territories of New France were
Canada, Acadia (later renamed Nova Scotia), and Louisiana. The inhabitants of Canada called themselves the Canadiens, and came mostly from northwestern France.
The early inhabitants of Acadia, or Acadiens, came mostly but not exclusively from the Southwestern region of France. Canadien explorers and fur traders would
come to be known as coureurs des bois, while those who settled on farms in Canada would come to be known as habitants. Many French Canadians are the descendants
of the King's Daughters of this era. Many also are the descendants of mixed French and Algonquin marriages.
</item 34>

<item 35>
Legends of the Fall
Legends of the Fall is a 1994 American epic historical drama film directed by Edward Zwick and starring Brad Pitt, Anthony Hopkins, Aidan Quinn, Julia Ormond
and Henry Thomas. Based on the 1979 novella of the same title by Jim Harrison, the film is about three brothers and their father living in the wilderness and
plains of Montana in the early 20th century and how their lives are affected by nature, history, war, and love. The film's time frame spans from World War I
through the Prohibition era, ending with a brief scene set in 1963. The film was nominated for three Academy Awards and won for Best Cinematography (John Toll).
Both the film and book contain occasional Cornish language terms, the Ludlows being a Cornish emigrant family.
</item 35>

<item 36>
Scarlett O'Hara
deceased) Eleanor Butler (mother - in - law in sequel Scarlett) Ross Butler (brother - in - law named in Scarlett) Rosemary Butler (sister - in - law) Pauline
Robillard (maternal aunt) Eulalie Robillard (maternal aunt) Philippe Robillard (cousin of her mother) James O'Hara (paternal uncle) Andrew O'Hara (paternal
uncle) Pierre Robillard (maternal grandfather) Solange Prudhomme Robillard (maternal grandmother) Katie Scarlett O'Hara (paternal grandmother) Will Benteen
(brother - in - law) Unnamed Benteen (niece or nephew, via Suellen and Will) Melanie Hamilton (sister - in - law) Beau Wilkes (nephew) Religion Roman
Catholicism Nationality Confederate, American
</item 36>

<item 37>
Huguenots
In the early years, many Huguenots also settled in the area of present-day Charleston, South Carolina. In 1685, Rev. Elie Prioleau from the town of Pons in
France, was among the first to settle there. He became pastor of the first Huguenot church in North America in that city. After the Revocation of the Edict of
Nantes in 1685, several Huguenot families of Norman and Carolingian nobility and descent, including Edmund Bohun of Suffolk England from the Humphrey de Bohun
line of French royalty descended from Charlemagne, Jean Postell of Dieppe France, Alexander Pepin, Antoine Poitevin of Orsement France, and Jacques de Bordeaux
of Grenoble, immigrated to the Charleston Orange district. They were very successful at marriage and property speculation. After petitioning the British Crown
in 1697 for the right to own land in the Baronies, they prospered as slave owners on the Cooper, Ashepoo, Ashley and Santee River plantations they purchased
from the British Landgrave Edmund Bellinger. Some of their descendants moved into the Deep South and Texas, where they developed new plantations.
</item 37>

<item 38>
New Netherland
On August 27, 1664, four English frigates led by Richard Nicolls sailed into New Amsterdam's harbor and demanded New Netherland's surrender. They met no
resistance because numerous citizens' requests had gone unheeded for protection by a suitable Dutch garrison against ``the deplorable and tragic massacres ''by
the natives. That lack of adequate fortification, ammunition, and manpower made New Amsterdam defenseless, as well as the indifference from the West India
Company to previous pleas for reinforcement of men and ships against`` the continual troubles, threats, encroachments and invasions of the English neighbors.''
Stuyvesant negotiated successfully for good terms from his ``too powerful enemies ''. In the Articles of Transfer, he and his council secured the principle of
religious tolerance in Article VIII, which assured that New Netherlanders`` shall keep and enjoy the liberty of their consciences in religion'' under English
rule. The Articles were largely observed in New Amsterdam and the Hudson River Valley, but they were immediately violated by the English along the Delaware
River, where pillaging, looting, and arson were undertaken under the orders of English officer Sir Robert Carr, Kt.
</item 38>

<item 39>
British Empire
England's first permanent settlement in the Americas was founded in 1607 in Jamestown, led by Captain John Smith and managed by the Virginia Company. Bermuda
was settled and claimed by England as a result of the 1609 shipwreck there of the Virginia Company's flagship, and in 1615 was turned over to the newly formed
Somers Isles Company. The Virginia Company's charter was revoked in 1624 and direct control of Virginia was assumed by the crown, thereby founding the Colony of
Virginia. The London and Bristol Company was created in 1610 with the aim of creating a permanent settlement on Newfoundland, but was largely unsuccessful. In
1620, Plymouth was founded as a haven for puritan religious separatists, later known as the Pilgrims. Fleeing from religious persecution would become the motive
of many English would-be colonists to risk the arduous trans-Atlantic voyage: Maryland was founded as a haven for Roman Catholics (1634), Rhode Island (1636) as
a colony tolerant of all religions and Connecticut (1639) for Congregationalists. The Province of Carolina was founded in 1663.
</item 39>

<item 40>
Huguenots
A term used originally in derision, Huguenot has unclear origins. Various hypotheses have been promoted. The nickname may have been a combined reference to the
Swiss politician Besançon Hugues (died 1532) and the religiously conflicted nature of Swiss republicanism in his time, using a clever derogatory pun on the name
Hugues by way of the Dutch word Huisgenoten (literally housemates), referring to the connotations of a somewhat related word in German Eidgenosse (Confederates
as in "a citizen of one of the states of the Swiss Confederacy"). Geneva was John Calvin's adopted home and the centre of the Calvinist movement. In Geneva,
Hugues, though Catholic, was a leader of the "Confederate Party", so called because it favoured independence from the Duke of Savoy through an alliance between
the city-state of Geneva and the Swiss Confederation.
</item 40>

<item 41>
Huguenots
The revocation forbade Protestant services, required education of children as Catholics, and prohibited emigration. It proved disastrous to the Huguenots and
costly for France. It precipitated civil bloodshed, ruined commerce, and resulted in the illegal flight from the country of hundreds of thousands of
Protestants, many of whom became intellectuals, doctors and business leaders in Britain as well as Holland, Prussia, and South Africa. Four thousand emigrated
to the North American colonies, where they settled in New York and Virginia, especially. The English welcomed the French refugees, providing money from both
government and private agencies to aid their relocation. Those Huguenots who stayed in France became Catholics and were called "new converts".
</item 41>

<item 42>
Ashkenazi Jews
Historical records show evidence of Jewish communities north of the Alps and Pyrenees as early as the 8th and 9th century. By the 11th century Jewish settlers,
moving from southern European and Middle Eastern centers, appear to have begun to settle in the north, especially along the Rhine, often in response to new
economic opportunities and at the invitation of local Christian rulers. Thus Baldwin V, Count of Flanders, invited Jacob ben Yekutiel and his fellow Jews to
settle in his lands; and soon after the Norman Conquest of England, William the Conqueror likewise extended a welcome to continental Jews to take up residence
there. Bishop Rüdiger Huzmann called on the Jews of Mainz to relocate to Speyer. In all of these decisions, the idea that Jews had the know-how and capacity to
jump-start the economy, improve revenues, and enlarge trade seems to have played a prominent role. Typically Jews relocated close to the markets and churches in
town centres, where, though they came under the authority of both royal and ecclesiastical powers, they were accorded administrative autonomy.
</item 42>

<item 43>
Huguenots
The label Huguenot was purportedly first applied in France to those conspirators (all of them aristocratic members of the Reformed Church) involved in the
Amboise plot of 1560: a foiled attempt to wrest power in France from the influential House of Guise. The move would have had the side effect of fostering
relations with the Swiss. Thus, Hugues plus Eidgenosse by way of Huisgenoten supposedly became Huguenot, a nickname associating the Protestant cause with
politics unpopular in France.[citation needed]
</item 43>

<item 44>
Hampton Falls, New Hampshire
Hampton Falls (formerly the Third Parish and Hampton falls) is a New England town in Rockingham County, New Hampshire, United States. The population was 2,236
at the 2010 census.
</item 44>

<item 45>
Huguenots
Louis XIV gained the throne in 1643 and acted increasingly aggressively to force the Huguenots to convert. At first he sent missionaries, backed by a fund to
financially reward converts to Catholicism. Then he imposed penalties, closed Huguenot schools and excluded them from favored professions. Escalating, he
instituted dragonnades, which included the occupation and looting of Huguenot homes by military troops, in an effort to forcibly convert them. In 1685, he
issued the Edict of Fontainebleau, revoking the Edict of Nantes and declaring Protestantism illegal.[citation needed]
</item 45>

<item 46>
Huguenots
Barred by the government from settling in New France, Huguenots led by Jessé de Forest, sailed to North America in 1624 and settled instead in the Dutch colony
of New Netherland (later incorporated into New York and New Jersey); as well as Great Britain's colonies, including Nova Scotia. A number of New Amsterdam's
families were of Huguenot origin, often having emigrated as refugees to the Netherlands in the previous century. In 1628 the Huguenots established a
congregation as L'Église française à la Nouvelle-Amsterdam (the French church in New Amsterdam). This parish continues today as L'Eglise du Saint-Esprit, part
of the Episcopal (Anglican) communion, and welcomes Francophone New Yorkers from all over the world. Upon their arrival in New Amsterdam, Huguenots were offered
land directly across from Manhattan on Long Island for a permanent settlement and chose the harbor at the end of Newtown Creek, becoming the first Europeans to
live in Brooklyn, then known as Boschwick, in the neighborhood now known as Bushwick.
</item 46>

<item 47>
History of the Puritans in North America
Other Puritans were convinced that New England could provide a religious refuge, and the enterprise was reorganized as the Massachusetts Bay Company. In March
1629, it succeeded in obtaining from King Charles a royal charter for the establishment of the Massachusetts Bay Colony. In 1630, the first ships of the Great
Puritan Migration sailed to the New World, led by John Winthrop.
</item 47>

<item 48>
Snow White and the Huntsman
Principal photography took place in the United Kingdom. The beach scenes were predominantly filmed in Pembrokeshire, on the Marloes Sands beach near the village
of Marloes between September 26 and 29, 2011. Though the beach was not closed to the public during filming, as filming progressed, certain parts were advised to
be off limits. A computer - generated castle was set on nearby Gateholm island. A field above the beach was used for production purposes, and a special wooden
ramp was built for vehicles and horses to access the beach. The film used academic consultants from the University of Chichester and the University of Oxford
for back - up research on fairy tales and medieval battles. The English band Florence and the Machine recorded ``Breath of Life ''exclusively for the film,
which was reportedly inspired by Theron's character Queen Ravenna.
</item 48>

<item 49>
Jacques Varennes
Jacques Varennes (September 6, 1894 – November 8, 1958) was a French film actor who appeared in around seventy films during his career. He appeared in Maurice
Tourneur's 1938 historical film "The Patriot".
</item 49>

<item 50>
Mayflower Compact
In the name of God, Amen. We, whose names are underwritten, the loyal subjects of our dread Sovereign Lord King James, by the Grace of God, of Great Britain,
France, and Ireland, King, defender of the Faith, etc.
</item 50>
=== END ITEM id=e9bf0dac338a0556 ===
