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

=== ITEM id=77ae3db0422e8737 ===
Gold sentences and facts:
Sentence 0: 2016 production of still wine State Production ( gal ) Production ( % ) Alabama 34,966 0.004 % Arizona 190,008 0.024 % Arkansas 246,363 0.031 % California 680,272,512 84.354 % Colorado 556,994 0.069 % Connecticut 134,517 0.017 % Florida 1,634,103 0.203 % Georgia 276,144 0.034 % Idaho 497,007 0.062 % Illinois 391,805 0.049 % Indiana 1,411,540 0.175 % Iowa 335,522 0.042 % Kansas 104,129 0.013 % Kentucky 2,176,059 0.270 % Louisiana 38,232 0.005 % Maine 48,222 0.006 % Maryland 436,185 0.054 % Massachusetts 792,884 0.098 % Michigan 2,576,238 0.319 % Minnesota 331,946 0.041 % Missouri 993,831 0.123 % Montana 33,445 0.004 % Nebraska 120,366 0.015 % New Hampshire 159,316 0.020 % New Jersey 1,832,325 0.227 % New Mexico 749,818 0.093 % New York 27,969,308 3.468 % North Carolina 1,903,060 0.236 % Ohio 5,938,738 0.736 % Oklahoma 70,204 0.009 % Oregon 11,822,972 1.466 % Pennsylvania 12,405,181 1.538 % South Carolina 77,842 0.010 % South Dakota 139,738 0.017 % Tennessee 1,279,752 0.159 % Texas 1,907,299 0.237 % Vermont 2,172,526 0.269 % Virginia 2,157,395 0.268 % Washington 40,747,190 5.053 % West Virginia 40,733 0.005 % Wisconsin 1,129,405 0.140 % Others 312,051 0.039 % Sum 806,447,891 100 %
  Fact 0.0: The table reports the 2016 production of still wine.
  Fact 0.1: Alabama produced 34,966 gallons of still wine in 2016, which is 0.004 percent of production.
  Fact 0.2: Arizona produced 190,008 gallons of still wine in 2016, which is 0.024 percent of production.
  Fact 0.3: Arkansas produced 246,363 gallons of still wine in 2016, which is 0.031 percent of production.
  Fact 0.4: California produced 680,272,512 gallons of still wine in 2016, which is 84.354 percent of production.
  Fact 0.5: Colorado produced 556,994 gallons of still wine in 2016, which is 0.069 percent of production.
  Fact 0.6: Connecticut produced 134,517 gallons of still wine in 2016, which is 0.017 percent of production.
  Fact 0.7: Florida produced 1,634,103 gallons of still wine in 2016, which is 0.203 percent of production.
  Fact 0.8: Georgia produced 276,144 gallons of still wine in 2016, which is 0.034 percent of production.
  Fact 0.9: Idaho produced 497,007 gallons of still wine in 2016, which is 0.062 percent of production.
  Fact 0.10: Illinois produced 391,805 gallons of still wine in 2016, which is 0.049 percent of production.
  Fact 0.11: Indiana produced 1,411,540 gallons of still wine in 2016, which is 0.175 percent of production.
  Fact 0.12: Iowa produced 335,522 gallons of still wine in 2016, which is 0.042 percent of production.
  Fact 0.13: Kansas produced 104,129 gallons of still wine in 2016, which is 0.013 percent of production.
  Fact 0.14: Kentucky produced 2,176,059 gallons of still wine in 2016, which is 0.270 percent of production.
  Fact 0.15: Louisiana produced 38,232 gallons of still wine in 2016, which is 0.005 percent of production.
  Fact 0.16: Maine produced 48,222 gallons of still wine in 2016, which is 0.006 percent of production.
  Fact 0.17: Maryland produced 436,185 gallons of still wine in 2016, which is 0.054 percent of production.
  Fact 0.18: Massachusetts produced 792,884 gallons of still wine in 2016, which is 0.098 percent of production.
  Fact 0.19: Michigan produced 2,576,238 gallons of still wine in 2016, which is 0.319 percent of production.
  Fact 0.20: Minnesota produced 331,946 gallons of still wine in 2016, which is 0.041 percent of production.
  Fact 0.21: Missouri produced 993,831 gallons of still wine in 2016, which is 0.123 percent of production.
  Fact 0.22: Montana produced 33,445 gallons of still wine in 2016, which is 0.004 percent of production.
  Fact 0.23: Nebraska produced 120,366 gallons of still wine in 2016, which is 0.015 percent of production.
  Fact 0.24: New Hampshire produced 159,316 gallons of still wine in 2016, which is 0.020 percent of production.
  Fact 0.25: New Jersey produced 1,832,325 gallons of still wine in 2016, which is 0.227 percent of production.
  Fact 0.26: New Mexico produced 749,818 gallons of still wine in 2016, which is 0.093 percent of production.
  Fact 0.27: New York produced 27,969,308 gallons of still wine in 2016, which is 3.468 percent of production.
  Fact 0.28: North Carolina produced 1,903,060 gallons of still wine in 2016, which is 0.236 percent of production.
  Fact 0.29: Ohio produced 5,938,738 gallons of still wine in 2016, which is 0.736 percent of production.
  Fact 0.30: Oklahoma produced 70,204 gallons of still wine in 2016, which is 0.009 percent of production.
  Fact 0.31: Oregon produced 11,822,972 gallons of still wine in 2016, which is 1.466 percent of production.
  Fact 0.32: Pennsylvania produced 12,405,181 gallons of still wine in 2016, which is 1.538 percent of production.
  Fact 0.33: South Carolina produced 77,842 gallons of still wine in 2016, which is 0.010 percent of production.
  Fact 0.34: South Dakota produced 139,738 gallons of still wine in 2016, which is 0.017 percent of production.
  Fact 0.35: Tennessee produced 1,279,752 gallons of still wine in 2016, which is 0.159 percent of production.
  Fact 0.36: Texas produced 1,907,299 gallons of still wine in 2016, which is 0.237 percent of production.
  Fact 0.37: Vermont produced 2,172,526 gallons of still wine in 2016, which is 0.269 percent of production.
  Fact 0.38: Virginia produced 2,157,395 gallons of still wine in 2016, which is 0.268 percent of production.
  Fact 0.39: Washington produced 40,747,190 gallons of still wine in 2016, which is 5.053 percent of production.
  Fact 0.40: West Virginia produced 40,733 gallons of still wine in 2016, which is 0.005 percent of production.
  Fact 0.41: Wisconsin produced 1,129,405 gallons of still wine in 2016, which is 0.140 percent of production.
  Fact 0.42: Other states produced 312,051 gallons of still wine in 2016, which is 0.039 percent of production.
  Fact 0.43: The total 2016 production of still wine was 806,447,891 gallons, which is 100 percent.

Retrieved items:
<item 1>
American wine
Although a Vitis vinifera variety , it is a grape of `` very modest '' quality . Jean - Louis Vignes was one of the early settlers to use a higher quality
vinifera in his vineyard near Los Angeles . The first winery in the United States to become commercially successful was founded in Cincinnati , Ohio in the
mid-1830s by Nicholas Longworth . He made a sparkling wine from Catawba grapes . By 1855 Ohio had 1500 acres in vineyards , according to travel writer Frederick
Law Olmsted , who said it was more than in Missouri and Illinois , which each had 1100 acres in wine . German immigrants from the late 1840s had been
instrumental in building the wine industry in those states . In the 1860s , vineyards in the Ohio River Valley were attacked by Black rot . This prompted
several winemakers to move north to the Finger Lakes region of western New York . During this time , the Missouri wine industry , centered on the German colony
in Hermann , was expanding rapidly along both shores of the Missouri River west of St. Louis .
</item 1>

<item 2>
American wine
labeling laws 5 Three - tier distribution 6 Largest producers 7 See also 8 References 9 Further reading 10 External links History ( edit ) Main article :
History of American wine Sparkling wine made from a second label of Pleasant Valley Wine Company in New York which was the first bonded winery in the United
States . The first Europeans to explore North America , a Viking expedition from Greenland , called it Vinland because of the profusion of grape vines they
found . The earliest wine made in what is now the United States was produced between 1562 and 1564 by French Huguenot settlers from Scuppernong grapes at a
settlement near Jacksonville , Florida . In the early American colonies of Virginia and the Carolinas , wine making was an official goal laid out in the
founding charters . However , settlers discovered that the wine made from the various native grapes had flavors which were unfamiliar and which they did not
like . This led to repeated efforts to grow the familiar European Vitis vinifera varieties , beginning with the Virginia Company exporting French vinifera vines
with French vignerons to Virginia in 1619 .
</item 2>

<item 3>
American wine
There were 187 distinct AVAs designated under U.S. law as of April 2007 . Appellation labeling laws ( edit ) In order to have an AVA appear on a wine label , at
least 85 % of the grapes used to produce the wine must be grown in the AVA . With the larger state and county appellations the laws vary depending on the area .
For a County Appellation , 75 % of the grapes used must be from that county . If grapes are from two or three contiguous counties , a label can have a
multi-county designation so long as the percentages used from each county are clearly on the label . For the majority of U.S. States the State Appellation
requires 75 % of the grapes in the wine to be grown in the state . Texas requires 75 % , but if an AVA is used like `` Texas Hill Country '' or `` Texas High
Plains , '' 85 % Texas grapes must be used . California and Oregon require 100 % . If grapes are from two to three contiguous states a wine can be made under a
multi-state designations following the same requirements as the multi-county appellation .
</item 3>

<item 4>
American wine
wine region and AVA portal All American Wineries U.S. winery and vineyard guide Free the Grapes : State wine shipment laws Doubtless as Good : Thomas Jefferson
's Dream for American Wine Fulfilled An online exhibition from the National Museum of American History , Smithsonian Institution American wine States Alabama
Alaska Arizona Arkansas California Colorado Connecticut Delaware Florida Georgia Hawaii Idaho Illinois Indiana Iowa Kansas Kentucky Louisiana Maine Maryland
Massachusetts Michigan Minnesota Mississippi Missouri Montana Nebraska Nevada New Hampshire New Jersey New Mexico New York North Carolina North Dakota Ohio
Oklahoma Oregon Pennsylvania Rhode Island South Carolina South Dakota Tennessee Texas Utah Vermont Virginia Washington West Virginia Wisconsin Wyoming Wine by
country Africa Algeria Egypt Ethiopia Morocco Namibia South Africa Tanzania Tunisia Asia Armenia Azerbaijan Bhutan China Georgia India Iran Israel Japan Jordan
Kazakhstan Lebanon Nepal Palestine Philippines Vietnam Europe Albania Austria Belgium Bulgaria Croatia Cyprus Czech Republic Denmark France Germany Greece
Hungary Ireland Italy Latvia Liechtenstein Luxembourg Macedonia Malta Moldova Montenegro Netherlands Poland Portugal Romania Russia San Marino Serbia Slovakia
Slovenia Spain Sweden Switzerland Turkey Ukraine United Kingdom North America Canada Mexico United States Oceania Australia New Zealand South America Argentina
Bolivia Brazil Chile Paraguay Peru Uruguay Agriculture in the United States History History African - American history Industries Almond Apple Banana Blueberry
Cherry Christmas tree Citrus Corn Cotton Maple syrup Onion Pepper Rice Spinach Strawberry
</item 4>

<item 5>
American wine
American wine - wikipedia American wine Jump to : navigation , search American wine has been produced for over 300 years . Today , wine production is undertaken
in all fifty states , with California producing 89 percent of all US wine . The United States is the fourth - largest wine producing country in the world after
France , Italy , and Spain . The North American continent is home to several native species of grape , including Vitis labrusca , Vitis riparia , Vitis
rotundifolia , and Vitis vulpina . But the wine making industry is based on the cultivation of the European Vitis vinifera , which was introduced by European
settlers . With more than 1,100,000 acres ( 4,500 km ) under vine , the United States is the sixth-most planted country in the world after France , Italy ,
Spain , China and Turkey . Contents ( hide ) 1 History 2 Wine regions 2.1 Production by state 3 Appellation system 3.1 Appellation labeling laws 3.2
Semi-generic wines 3.3 Fighting varietals 4 Other U.S.
</item 5>

<item 6>
American wine
The Oxford Companion to Wine Third Edition , p. 720 ; Oxford University Press , 2006 , ISBN 0 - 19 - 860990 - 6 Jump up ^ D. Shaw & A. Bahney , The New York
Times ( October 31 , 2003 ) JOURNEYS ; Welcome to Napa Nation Jump up ^ `` Alcohol and Tobacco Tax and Trade Bureau : Statistical Report -- Wine ( Reporting
Period : January 2016 - December 2016 ) , 17 May 2017 '' ( PDF ) . Retrieved 5 June 2017 . Jump up ^ H. Johnson & J. Robinson The World Atlas of Wine pg 269
Mitchell Beazley Publishing 2005 ISBN 1 - 84000 - 332 - 4 Jump up ^ Alcohol and Tobacco Tax and Trade Bureau U.S. Viticultural Areas Archived 2015 - 03 - 19 at
the Wayback Machine . Updated as of 4 / 23 / 2007 Jump up ^ `` Texas Wine Labeling , What Exactly is Texas Wine ? Texas Wine Lover '' . txwinelover.com .
Retrieved 2017 - 02 - 15 .
</item 6>

<item 7>
American wine
Prior to the early 1970s , all grapes had to be from the vintage year . All labels must list the alcohol content based on percentage by volume . For bottles
labeled as varietals at least 75 % of the grape must be of the variety . In Oregon , the requirement is 90 % . American wine labels are also required to list if
they contain sulfites and carry the Surgeon General 's warning about alcohol consumption . Three - tier distribution ( edit ) Following the repeal of
Prohibition , the United States federal government allowed each state to regulate its own production and sale of alcohol . For the majority of states this led
to the development of a three - tier distribution system between the producer , wholesaler and consumer . Depending on the state there are some exceptions ,
with wineries allowed to sell directly to consumers on site at the winery or to ship wine across state lines . Some states allow interstate sales through
e-commerce . In the 2005 case of Granholm v. Heald , the Supreme Court of the United States struck down state laws banning interstate shipments but allowing in
- state sales .
</item 7>

<item 8>
American wine
During the Great Depression , consumers demanded cheap `` jug wine '' ( so - called dago red ) and sweet , fortified ( high alcohol ) wine . Before Prohibition
dry table wines outsold sweet wines by three to one , but afterward , the ratio of demand changed dramatically . As a result , by 1935 , 81 % of California 's
production was sweet wines . For decades , wine production was low and limited . Leading the way to new methods of wine production was research conducted at the
University of California , Davis and some of the state universities in New York . Faculty at the universities published reports on which varieties of grapes
grew best in which regions , held seminars on winemaking techniques , consulted with grape growers and winemakers , offered academic degrees in viticulture ,
and promoted the production of quality wines . In the 1970s and 1980s , success by Californian winemakers in the northern part of the state helped to secure
foreign investment from other winemaking regions , most notably the Champenois of France . Winemakers also cultivated vineyards in Oregon and Washington , on
Long Island in New York , and numerous other new locales .
</item 8>

<item 9>
After Prohibition ended in 1933, most states set the purchase age at 21. Many lowered it to 18–20 in the 1970s, then restored 21 amid drunk-driving concerns; a
1984 federal highway-funding law prompted nationwide compliance by 1988 and was upheld in *South Dakota v. Dole*. U.S. wine is produced in all 50 states, with
California supplying roughly 84–89%; the industry revived after Prohibition through research
</item 9>

<item 10>
American wine
The first wine from First Vineyard was consumed by subscribers to the vineyard at John Postelthwaite 's house on March 21 , 1803 . Two 5 - gallon oak casks of
wine were taken to President Thomas Jefferson in Washington , D.C. in February 1805 . The vineyard continued until 1809 , when a killing freeze in May destroyed
the crop and many vines . The Dufour family abandoned Kentucky and migrated west to Vevay , Indiana , a center of a Swiss - immigrant community . In California
, the first vineyard and winery was established in 1769 by the Franciscan missionary Junípero Serra near San Diego . Later missionaries carried vines northward
; Sonoma 's first vineyard was planted around 1805 . California has two native grape varieties , but they make very poor quality wine . The California Wild
Grape ( Vitis californicus ) does not produce wine - quality fruit , although it sometimes is used as rootstock for wine grape varieties . The missionaries used
the Mission grape . ( In South America , this grape is known as criolla or `` colonialized European '' . )
</item 10>

<item 11>
American wine
842 0.010 % South Dakota 139,738 0.017 % Tennessee 1,279,752 0.159 % Texas 1,907,299 0.237 % Vermont 2,172,526 0.269 % Virginia 2,157,395 0.268 % Washington
40,747,190 5.053 % West Virginia 40,733 0.005 % Wisconsin 1,129,405 0.140 % Others 312,051 0.039 % Sum 806,447,891 100 % Appellation system ( edit ) Further
information : American Viticultural Area The early American appellation system was based on the political boundaries of states and counties . In September 1978
the Bureau of Alcohol , Tobacco and Firearms ( now Alcohol and Tobacco Tax and Trade Bureau ) developed regulations to establish American Viticultural Areas (
AVA ) based on distinct climate and geographical features . In June 1980 , the Augusta AVA in Missouri was established as the first American Viticultural Area
under the new appellation system . For the sake of wine labeling purposes , all the states and county appellations were grandfathered in as appellations .
</item 11>

<item 12>
American wine
This Supreme Court decision meant that states could decide to allow both out - of - state wine sales and in - state sales , or ban both together . Convenience
stores and retail stores are large distributors of wine , with over 175,000 outlets that sell wine across the United States . In addition , there are around
332,000 other locations ( bars , restaurants , etc . ) that sell wine , contributing to the $30 + billion in annual sales over the past three years . In 2010 ,
the average monthly per - store sales of wine jumped to nearly $12,000 from $9,084 in 2009 . The average gross margin dollars from wine increased to $3,324 from
$2,616 in the year prior , with gross margin percentages up to an average 28.2 percent in 2010 , versus 27 percent in 2009 . Largest producers ( edit ) As of
2005 The largest producers of American wine . E & J Gallo Winery - Accounts for more than a quarter of all U.S. wine sales and is the second largest producer in
the world .
</item 12>

<item 13>
American wine
wine sales and is the second largest producer in the world . Constellation Brands - With foreign wine holdings Constellation is the largest producer in the
world and includes Robert Mondavi Winery and Columbia Winery in its portfolio The Wine Group - San Francisco - based business which owns the Franzia box wine
label , Concannon Vineyard and Mogen David kosher wine . Bronco Wine Company - Owners of the Charles Shaw wine `` Two Buck Chuck '' line which accounts for
nearly 5 million of Bronco 's annual average 9 million cases per year . Diageo - UK based company with American holdings in Sterling Vineyards , Beaulieu
Vineyard and Chalone Vineyard Brown - Forman Corporation - Owners of the Korbel Champagne Cellars brand Beringer Blass - Australian based wine division of
Foster 's Group and owner of the Beringer wine and Stags ' Leap Winery brands Jackson Wine Estates - Owners of the Kendall - Jackson brand See also ( edit )
Wine portal American Viticultural Area Globalization of wine Judgment of Paris References ( edit ) Jump up ^ United States Department of Agriculture `` Global
Wine Report August 2006 Archived April 8 , 2008 , at the Wayback Machine.
</item 13>

<item 14>
American wine
Louis . By the end of the century , the state was second to California in wine production . In the late 19th century , the phylloxera epidemic in the West and
Pierce 's disease in the East ravaged the American wine industry . Prohibition in the United States began when the state of Maine became the first state to go
completely dry in 1846 . Nationally , Prohibition was implemented after ratification by the states of the Eighteenth Amendment to the United States Constitution
in 1920 , which forbade the manufacturing , sale and transport of alcohol . Exceptions were made for sacramental wine used for religious purposes , and some
wineries were able to maintain minimal production under those auspices , but most vineyards ceased operations . Others resorted to bootlegging . Home winemaking
also became common , allowed through exemptions for sacramental wines and production for home use . Following the repeal of Prohibition in 1933 , operators
tried to revive the American wine making industry , which was nearly ended . Many talented winemakers had died , vineyards had been neglected or replanted with
table grapes , and Prohibition had changed Americans ' taste in wines .
</item 14>

<item 15>
American wine
American wine or United States is a rarely used appellation that classifies a wine made from anywhere in the United States , including Puerto Rico and
Washington , D.C. . Wines with this designation are similar to the French wine vin de table and can not include a vintage year . By law this is the only
appellation allowed for bulk wines exported to other counties . Semi-generic wines ( edit ) An example of American wines using semi-generic labels of burgundy ,
chablis , etc . Current U.S. laws allow American made wines to be labeled as `` American Burgundy '' or `` California champagne '' , even though these names are
restricted in Europe . U.S. laws only restrict usage to include the qualifying area of origin to go with these semi-generic names . Other semi-generic names in
the United States include Claret , Chablis , Chianti , Madeira , Malaga , Marsala , Moselle , Port , Rhine wine , Sauternes ( commonly spelled on U.S. wine
labels as Sauterne or Haut Sauterne ) , Sherry and Tokay . European Union officials have been working with their U.S.
</item 15>

<item 16>
American wine has a 300-year history and is produced in all 50 states, though California accounts for about 84–89% of output; the U.S. ranks fourth globally.
European Vitis vinifera underpins the industry, alongside native and hybrid grapes. Early vineyards began in Florida, Virginia, Kentucky and California;
Prohibition devastated production, which later revived through university research and quality-focused winemaking. Major regions include the West Coast, New
York and other states. The
</item 16>

<item 17>
American wine
Rocky Mountain Region -- Notably Idaho and Colorado Southwestern United States -- Notably Texas and New Mexico Midwestern United States -- Notably Missouri and
Illinois Great Lakes region -- Notably Michigan , northern New York and Ohio East Coast of the United States -- Notably western New York State and eastern Long
Island , New Jersey , Pennsylvania , Virginia , North Carolina and Florida . Production by state ( edit ) Production of still wine per state in 2016 was as
follows : 2016 production of still wine State Production ( gal ) Production ( % ) Alabama 34,966 0.004 % Arizona 190,008 0.024 % Arkansas 246,363 0.031 %
California 680,272,512 84.354 % Colorado 556,994 0.069 % Connecticut 134,517 0.017 % Florida 1,634,103 0.203 % Georgia 276,144 0.034 % Idaho 497,007 0.062 %
Illinois 391,805 0.049 % Indiana 1,411,540 0.175 % Iowa 335,522 0.042 % Kansas 104,129 0.013 % Kentucky 2,
</item 17>

<item 18>
American wine
522 0.042 % Kansas 104,129 0.013 % Kentucky 2,176,059 0.270 % Louisiana 38,232 0.005 % Maine 48,222 0.006 % Maryland 436,185 0.054 % Massachusetts 792,884 0.098
% Michigan 2,576,238 0.319 % Minnesota 331,946 0.041 % Missouri 993,831 0.123 % Montana 33,445 0.004 % Nebraska 120,366 0.015 % New Hampshire 159,316 0.020 %
New Jersey 1,832,325 0.227 % New Mexico 749,818 0.093 % New York 27,969,308 3.468 % North Carolina 1,903,060 0.236 % Ohio 5,938,738 0.736 % Oklahoma 70,204
0.009 % Oregon 11,822,972 1.466 % Pennsylvania 12,405,181 1.538 % South Carolina 77,842 0.010 % South Dakota 139,738 0.
</item 18>

<item 19>
American wine
August 8 , 2013 . Retrieved January 5 , 2014 . Jump up ^ `` Category Close Up : Pouring on the Profits - NACS Online -- Magazine -- Past Issues -- 2011 --
November 2011 '' . www.nacsonline.com . Retrieved 28 May 2017 . Jump up ^ T. Stevenson The Sotheby 's Wine Encyclopedia Fourth Edition pg 468 Dorling Kindersly
2005 ISBN 0 - 7566 - 1324 - 8 Further reading ( edit ) Clarke , Oz . Oz Clarke 's New Encyclopedia of Wine . NY : Harcourt Brace , 1999 . Johnson , Hugh .
Vintage : The Story of Wine . NY : Simon & Schuster , 1989 . Taber , George M. Judgment of Paris : California vs. France and the Historic 1976 Paris Tasting
that Revolutionized Wine . NY : Scribner , 2005 . External links ( edit ) Appellation America.com U.S. wine region and AVA portal All American Wineries U.S.
</item 19>

<item 20>
American wine
Americans became more educated about wines and increased their demand for high - quality wine . All 50 states now have some acreage in vineyard cultivation . By
2004 , 668 million gallons ( 25.3 million hectoliters ) of wine were consumed in the United States . Today , the U.S. produces over 800 million gallons of wine
a year , of which California produces more than 84 % , followed by Washington , New York , Pennsylvania , and Oregon . In the second decade of the 21st century
, the US wine industry faces the growing challenges of competition from international exports and managing domestic regulations on interstate sales and shipment
of wine . Wine regions ( edit ) The Pacific Northwest includes in the winemaking regions of Washington State where varieties like Cabernet Sauvignon are grown .
There are nearly 3,000 commercial vineyards in the United States , and at least one winery in each of the 50 states . West Coast -- More than 90 % of the total
American wine production occurs in the states of California , Washington and Oregon .
</item 20>
=== END ITEM id=77ae3db0422e8737 ===

=== ITEM id=706c26474e9668e0 ===
Gold sentences and facts:
Sentence 0: The Rana rulers of Nepal made Vikram Samvat the official Hindu calendar in 1901 CE , which started as Samvat 1958 . In Nepal , the new year begins with the first day of the month of Baishakh , which usually falls within the months of April -- May in the Gregorian calendar . The first day of the new year is passionately celebrated in a historical carnival that takes place every year in Bhaktapur , called Bisket Jatra.As before , from 2007 AD Nepal Sambat is recognized as the national calender .
  Fact 0.0: The Rana rulers of Nepal made Vikram Samvat the official Hindu calendar.
  Fact 0.1: The Rana rulers made Vikram Samvat the official Hindu calendar in 1901 CE.
  Fact 0.2: Vikram Samvat started as Samvat 1958.
  Fact 0.3: In Nepal the new year begins on the first day of the month of Baishakh.
  Fact 0.4: Baishakh usually falls within April to May in the Gregorian calendar.
  Fact 0.5: The first day of the new year is passionately celebrated in a historical carnival called Bisket Jatra.
  Fact 0.6: The Bisket Jatra carnival takes place every year in Bhaktapur.
  Fact 0.7: As before, from 2007 AD, Nepal Sambat is recognized as the national calendar.
Sentence 1: Vikram Samvat ( Hindi : विक्रम सम्वत् , Nepali : विक्रम सम्वत् ) ( abbreviated as V.S. ( or VS ) or B.S. ( or BS ) ) ; Listen ( help info ) ) is the historical Hindu calendar of India and Nepal . It uses lunar months and solar sidereal year ( see : Vedic time keeping ) . It is used as the official calendar in Nepal .
  Fact 1.0: Vikram Samvat is written in Hindi as विक्रम सम्वत्.
  Fact 1.1: Vikram Samvat is written in Nepali as विक्रम सम्वत्.
  Fact 1.2: Vikram Samvat is abbreviated as V.S. or VS.
  Fact 1.3: Vikram Samvat is abbreviated as B.S. or BS.
  Fact 1.4: Vikram Samvat is the historical Hindu calendar of India and Nepal.
  Fact 1.5: Vikram Samvat uses lunar months.
  Fact 1.6: Vikram Samvat uses the solar sidereal year.
  Fact 1.7: Vikram Samvat is used as the official calendar in Nepal.

Retrieved items:
<item 1>
Vikram Samvat
Sarasvati was repatriated , although Gandharvasena himself was forgiven . The defeated king retired to the forest , where he was killed by a tiger . His son ,
Vikramaditya , being brought up in the forest , had to rule from Pratishthana ( modern Paithan in Maharashtra ) . Later on , Vikramaditya invaded Ujjain and
drove away the Śakas . To commemorate this event , he started a new era called the `` Vikrama era '' . The Ujjain calendar started around 58 -- 56 BCE , and the
subsequent Shaka era calendar was started in 78 CE at Pratishthana . Historicity of the legends ( edit ) The association of the era beginning in 57 BCE with
Vikramaditya is not found in any source before the 9th century CE . The earlier sources call this era by various names , including Kṛṭa ( 343 CE and 371 CE ) ,
Kritaa ( 404 CE ) , the era of the Malava tribe ( 424 CE ) , or simply , Samvat .
</item 1>

<item 2>
Vikram Samvat
Republican Germanic Greek Hindu Inca Macedonian Maya Haab ' Tzolk'in Muisca Pentecontad Pisan Rapa Nui Roman calendar Rumi Soviet Swedish Turkmen By specialty
Holocene ( anthropological ) Proleptic Gregorian / Proleptic Julian ( historiographical ) Darian ( Martian ) Dreamspell ( New Age ) Discordian / Pataphysical (
surreal ) Proposals Calendar reform Hanke -- Henry Permanent International Fixed Pax Positivist Symmetry454 Tranquility World New Earth Time Fictional Discworld
Greyhawk Middle - earth Stardate Star Wars ( Galactic Standard Calendar ) Displays and applications Electronic Perpetual Wall Year naming and numbering
Terminology Era Epoch Regnal name Regnal year Year zero Systems Ab urbe condita Anno Domini / Common Era Anno Mundi Assyrian Before Present Chinese Imperial
Chinese Minguo Human Era Japanese Korean Seleucid Spanish Yugas Satya Treta Dvapara Kali Vietnamese List of calendars Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Vikram_Samvat&oldid=822253746 '' Categories : Specific calendars Nepali calendar Hindu calendar Memorials to
Vikramaditya Calendar eras
</item 2>

<item 3>
Vikram Samvat
The earliest known inscription that calls the era `` Vikrama '' is from 842 CE . This inscription of Chauhana ruler Chandamahasena was found at Dholpur , and is
dated Vikrama Samvat 898 , Vaishakha Shukla 2 , Chanda ( 16 April 842 CE ) . The earliest known inscription that associates this era with a king called
Vikramaditya is dated 971 CE . The earliest literary work that connects the era to Vikramaditya is Subhashita - Ratna - Sandoha ( 993 - 994 CE ) by the Jain
author Amitagati . For this reason , multiple authors believe that the Vikram Samvat was not started by Vikramaditya , who might be a purely legendary king or
the title adopted by a later king who renamed the era after himself . V.A. Smith and D.R. Bhandarkar believed that Chandragupta II adopted the title
Vikramaditya , and changed the name of the era to `` Vikrama Samvat '' .
</item 3>

<item 4>
Vikram Samvat
377 exactly ) mid-March to mid-April The exact length of each month is the time taken by the Sun to move through a full zodiac sign . History ( edit )
Vikramaditya legends ( edit ) The Jain monk Kalakacharya and the Saka King ( Kalakacharya Katha manuscript , Chhatrapati Shivaji Maharaj Vastu Sangrahalaya ,
Mumbai ) According to popular tradition , the legendary king Vikramaditya of Ujjain established the Vikrama Samvat era after defeating the Śakas . Kalakacharya
Kathanaka ( `` An account of the monk Kalakacharya '' ) by the Jain sage Mahesarasuri gives the following account : Gandharvasena , the then - powerful king of
Ujjain , abducted a nun called Sarasvati , who was the sister of the monk ( citation missing ) . The enraged monk sought the help of the Śaka ruler King Sahi in
Sistan . Despite heavy odds but aided by miracles , the Śaka king defeated Gandharvasena and made him a captive . Sarasvati was repatriated , although
Gandharvasena himself was forgiven .
</item 4>

<item 5>
Vikram Samvat
Retrieved 28 March 2012 . Jump up ^ Burgess , Ebenezer Translation of the Sûrya - Siddhânta : A text - book of Hindu astronomy , with notes and an appendix
Originally published : Journal of the American Oriental Society 6 ( 1860 ) 141 -- 498 Chapter 14 , Verse 12 Jump up ^ Burgess , Chapter 14 , Verse 10 Jump up ^
Burgess , Ebenezer Translation of the Sûrya - Siddhânta : A text - book of Hindu astronomy , with notes and an appendix Originally published : Journal of the
American Oriental Society 6 ( 1860 ) 141 -- 498 , Chapter 14 , Verse 9 ^ Jump up to : M. Srinivasachariar ( 1974 ) . History of Classical Sanskrit Literature .
Motilal Banarsidass . pp. 94 -- 111 . ISBN 9788120802841 . Jump up ^ Alf Hiltebeitel ( 2011 ) . Reading the Fifth Veda : Studies on the Mahābhārata . BRILL . p.
103 .
</item 5>

<item 6>
Vikram Samvat
See also ( edit ) Bikrami calendar Hindu calendars Vira Nirvana Samvat References ( edit ) Jump up ^ Richard Salomon ( 1398 ) . Indian Epigraphy : A Guide to
the Study of Inscriptions in Sanskrit , Prakrit , and the other Indo - Aryan Languages . Oxford University Press . pp. 181 -- 183 . ISBN 978 - 0 - 19 - 535666 -
3 . ^ Jump up to : Ashvini Agrawal ( 1989 ) . Rise and Fall of the Imperial Guptas . Motilal Banarsidass Publ . pp. 174 -- 175 . ISBN 978 - 81 - 208 - 0592 - 7
. Jump up ^ Encyclopedia of New Year 's Holidays Worldwide , William D. Crump , Publisher McFarland , 2014 p. 38 Jump up ^ `` Vikram Samvat should be declared
national calendar '' . The Free Press Journal . 15 February 2012 . Archived from the original on 26 April 2014 . Retrieved 28 March 2012 .
</item 6>

<item 7>
Public holidays in the United States
It is an ancient Hindu religious festival which has become popular with non-Hindus in many parts of South Asia , as well as people of other communities .
October or November ( depends on Hindu calendar ) Diwali Diwali ( English : / dɪˈwɑːliː / or English : / dɪˈvɑːliː / ) also called the Festival of lights ' `` ,
is an ancient Hindu festival celebrated in autumn every year . The festival spiritually signifies the victory of light over darkness , knowledge over ignorance
, good over evil , and hope over despair . The festival preparations and rituals typically extend over a five - day period , but the main festival night of
Diwali coincides with the darkest , new moon night of the Hindu Lunisolar month Kartik . In the Gregorian calendar , Diwali night falls between mid-October and
mid-November . Jewish holidays ( edit ) Main article : Hebrew calendar A Hanukkah menorah According to various sources , the three most commonly celebrated
Jewish holidays are Rosh Hashanah , Yom Kippur and Hanukkah .
</item 7>

<item 8>
Public holidays in the United States
Jump up ^ Sandra G. Gillen , CPPB. `` 2014 State Holidays Calendar Observed by OSP '' . Doa.louisiana.gov . Archived from the original on 2014 - 02 - 01 .
Retrieved 2014 - 03 - 03 . Jump up ^ `` The Official Web Site for The State of New Jersey State Holidays '' . Nj.gov . Retrieved 2014 - 03 - 03 . Jump up ^ ``
N.C. State Government Holiday Schedule for 2013 and 2014 '' . Ic.nc.gov . Retrieved 2014 - 03 - 03 . Jump up ^ `` North Dakota State Holidays 2014 '' . The
Holiday Schedule . Retrieved 2014 - 03 - 03 . Jump up ^ `` Official State Holidays '' . TN.gov . Archived from the original on 2013 - 05 - 29 . Retrieved 2014 -
03 - 03 . ^ Jump up to : Jean Mead , How and why Do Hindus Celebrate Divali ?
</item 8>

<item 9>
Vikram Samvat
Converting Vikram Samvat to CE ( edit ) While an approximate conversion can be made by subtracting 56 or 57 , a precise computation requires identification of
the version of Vikam Samvat that was used : Year expired ( default ) or current Kartikadi ( older or western India ) or Chaitradi ( modern Northern India ) .
Kartikadi starts 7 months later in Kartika . Until 12th century Kartikadi year was common even in North India . Months Amanta ( south ) or Purminata ( North ) .
Amanta Chaitra Krishna Paksha is Purminata Vaishakh Krishna Paksha . For the Shukla Paksh , the month is the same . Software named Pancanga is available to make
the calculations . Thus the date Vikram 1208 ( Kartikadi , expired ) , Vaishakh Krishna 5 ( Purnimanta ) , Thursday , is equivalent to Vikram 1209 ( Chaitradi ,
expired ) , Chaitra Krishna 5 ( Amanta ) , and to Thursday March 27 , 1152 .
</item 9>

<item 10>
Vikram Samvat
In India , the reformulated Saka Calendar is officially used ( although not for computing the dates of the traditional festivals ) , although in the Hindi
version of the Preamble of the Constitution of India , the date of adoption of the constitution , 26 November 1949 , is presented in Vikram Samvat ( Margsheersh
Shukla Saptami Samvat 2006 ) . There have been calls for the Vikram Samvat to replace Saka as India 's official calendar . Contents ( hide ) 1 Divisions of a
year 1.1 Lunar metrics 2 History 2.1 Vikramaditya legends 2.2 Historicity of the legends 3 Culture 4 Converting Vikram Samvat to CE 5 See also 6 References 7
Further reading Divisions of a year ( edit ) The classical Vikram Samvat uses lunar months and solar sidereal years . Because 12 months do not match a sidereal
year exactly , correctional months ( adhika māsa ) are added , or occasionally subtracted ( kshaya masa ) .
</item 10>

<item 11>
Vikram Samvat
New International Encyclopedia . 1905 . ( hide ) Calendars Systems Lunar Lunisolar Solar In wide use Astronomical Bengali Chinese Ethiopian Gregorian Hebrew
Hindu Iranian Islamic ISO Unix time In more limited use Akan Armenian Assyrian Bahá'í ( Badí ' ) Balinese pawukon Balinese saka Berber Buddhist Burmese Chinese
Coptic Gaelic Germanic Heathen Georgian Hebrew Hindu or Indian Vikram Samvat Saka Igbo Iranian Jalali ( medieval ) Hijri ( modern ) Zoroastrian Islamic Fasli
Tabular Jain Japanese Javanese Korean Juche Kurdish Lithuanian Malayalam Mongolian Melanau Nanakshahi Nepal Sambat Nisg̱a'a Oromo Romanian Somali Sesotho Slavic
Slavic Native Faith Tamil Thai lunar solar Tibetan Vietnamese Xhosa Yoruba Types Runic Mesoamerican Long Count Calendar round Christian variants Julian Revised
Liturgical year Eastern Orthodox Saints Historical Attic Aztec Tonalpohualli Xiuhpohualli Babylonian Bulgar Byzantine Celtic Cham Culāsakaraj Egyptian
Florentine French Republican Germanic Greek Hindu Inca Macedonian Maya Haab ' Tzolk'in Muisca
</item 11>

<item 12>
Vikram Samvat
Vikram Samvat - Wikipedia Vikram Samvat Jump to : navigation , search It has been requested that the title of this article be changed to Bikram Sambat . Please
see the relevant discussion on the discussion page . Do not move the page until the discussion has reached consensus for the change and is closed . It has been
suggested that Bikrami calendar be merged into this article . ( Discuss ) Proposed since October 2017 . Vikram Samvat ( Hindi : विक्रम सम्वत् , Nepali : विक्रम
सम्वत् ) ( abbreviated as V.S. ( or VS ) or B.S. ( or BS ) ) ; Listen ( help info ) ) is the historical Hindu calendar of India and Nepal . It uses lunar months
and solar sidereal year ( see : Vedic time keeping ) . It is used as the official calendar in Nepal . The Vikram Samvat has two alternative systems . It started
in 56 BCE in southern ( purnimanta ) and 57 -- 56 BCE in northern ( amanta ) systems of Hindu calendar .
</item 12>

<item 13>
Vikram Samvat
BRILL . p. 103 . ISBN 90 - 04 - 18566 - 6 . Jump up ^ Falk and Bennett ( 2009 ) , pp. 197 - 215 . Jump up ^ `` Gujarat CM to exchange Diwali - New Year
greetings with people '' . 19 October 2014 . Retrieved 24 October 2014 . Jump up ^ Pancanga ( version 3.14 ) Jump up ^ On a Jain Statue in the Horniman Museum ,
F. Kielhorn , Journal of the Royal Asiatic Society of Great Britain and Ireland , 1898 , p. 101 - 102 Further reading ( edit ) Wikisource has the text of the
1911 Encyclopædia Britannica article Vikramaditya . Harry Falk and Chris Bennett ( 2009 ) . `` Macedonian Intercalary Months and the Era of Azes . '' Acta
Orientalia 70 , pp. 197 -- 215 . `` The Dynastic Art of the Kushan '' , John Rosenfield . `` Samvat '' . New International Encyclopedia . 1905 . ( hide )
Calendars Systems
</item 13>

<item 14>
Vikram Samvat
Categories : Specific calendars Nepali calendar Hindu calendar Memorials to Vikramaditya Calendar eras Observances set by the Vikram Samvat calendar Hidden
categories : Articles to be merged from October 2017 All articles to be merged Use dmy dates from June 2017 Use Indian English from June 2017 All Wikipedia
articles written in Indian English Articles containing Hindi - language text Articles containing Nepali - language text Articles with hAudio microformats All
articles with unsourced statements Articles with unsourced statements from October 2013 Wikipedia articles incorporating a citation from the New International
Encyclopedia Talk Contents About Wikipedia Afrikaans Asturianu বাংলা Беларуская ( тарашкевіца ) ‎ भोजपुरी Brezhoneg Català Dansk Deutsch Ελληνικά Español
Esperanto Euskara فارسی Frysk Furlan Galego ગુજરાતી हिन्दी Italiano ಕನ್ನಡ ქართული Kiswahili Latviešu
</item 14>

<item 15>
Vikram Samvat
The Shukla Paksha in both systems coincides , most festivals occur in the Shukla Paksha . The era is named after King Vikramaditya of India . The lunisolar
Vikram Samvat calendar is 56.7 years ahead ( in count ) of the solar Gregorian calendar . For example , the year 2074 VS began in 2017 CE and will end in 2018
CE . The Rana rulers of Nepal made Vikram Samvat the official Hindu calendar in 1901 CE , which started as Samvat 1958 . In Nepal , the new year begins with the
first day of the month of Baishakh , which usually falls within the months of April -- May in the Gregorian calendar . The first day of the new year is
passionately celebrated in a historical carnival that takes place every year in Bhaktapur , called Bisket Jatra.As before , from 2007 AD Nepal Sambat is
recognized as the national calender .
</item 15>

<item 16>
Vikram Samvat
No . Name Nepali Hindi Days Corresponding Gregorian months Baishakh बैशाख बैशाख 30 / 31 ( 30.950 exactly ) mid-April to mid-May Jestha जेठ जेष्ठ 31 / 32 (
31.429 exactly ) mid-May to mid-June Ashadh असार आषाढ़ 31 / 32 ( 31.638 exactly ) mid-June to mid-July Shrawan साउन श्रावण or सावन 31 / 32 ( 31.463 exactly )
mid-July to mid-August 5 Bhadra भदौ भाद्र or भादो 31 / 32 ( 31.012 exactly ) mid-August to mid-September 6 Ashwin असोज आश्विन or कुआर / क्वार 30 / 31 ( 30.
</item 16>

<item 17>
Vikram Samvat
According to Rudolf Hoernlé , the king responsible for this change was Yashodharman : Hoernlé also believed that he conquered Kashmir , and is same person as
the `` Harsha Vikramaditya '' mentioned in Kalhana 's Rajatarangini . Earlier , some scholars believed that the Vikrama Samavat corresponded to the Azes era of
the Indo - Scythian ( Śaka ) king King Azes . However , this was disputed by Robert Bracey following discovery of an inscription of Vijayamitra , which is dated
in two eras . The theory seems to be now thoroughly discredited by Falk and Bennett , who place the inception of the Azes era in 47 -- 46 BCE . Culture ( edit )
The traditional New Year of Vikram Samvat is one of the many festivals of Nepal , marked by parties , family gatherings , the exchange of good wishes , and
participation in rituals to ensure good fortune in the coming year .
</item 17>

<item 18>
Vikram Samvat
It occurs in mid-April each year , and coincides with the traditional new year in Assam , Bengal , Burma , Cambodia , Kerala , Kashmir , Manipur , Odisha ,
Punjab , Sri Lanka , Tamil Nadu and Thailand . In addition to Nepal , the Vikram Samvat calendar is also recognized in North and East India , and in Gujarat
among Hindus . In Buddhist communities , the month of Baishakh is associated with Vesak or Buddha 's Birthday . It commemorates the birth , Enlightenment and
passing of Gautama Buddha on the first full moon day in May , except in a leap year when the festival is held in June . Although this festival is not held on
the same day as Pahela Baishakh , the holidays typically fall in the same month ( Baishakh ) of the Bengali , Hindu , and Theravada Buddhist calendars , and are
related historically through the spread of Hinduism and Buddhism in South Asia . In Gujarat , the second day of Diwali is celebrated as the first day of the
Vikram Samvat calendar which is the first day of the month Kartik .
</item 18>

<item 19>
Vikram Samvat
428 exactly ) mid-September to mid-October 7 Kartik कार्तिक कार्तिक 29 / 30 ( 29.879 exactly ) mid-October to mid-November 8 Mangsir मंसिर मार्ग or मंसिर / अगहन
29 / 30 ( 29.475 exactly ) mid-November to mid-December 9 Poush पुष पौष or पुष / पूस 29 / 30 ( 29.310 exactly ) mid-December to mid-January 10 Magh माघ माघ 29 /
30 ( 29.457 exactly ) mid-January to mid-February 11 Falgun फागुन फाल्गुन 29 / 30 ( 29.841 exactly ) mid-February to mid-March 12 Chaitra चैत चैत्र 30 / 31 (
30.
</item 19>

<item 20>
Vikram Samvat
Lunar metrics ( edit ) A Tithi or lunar day is defined as the time it takes for the longitudinal angle between the moon and the Sun to increase by 12 ° . Tithis
begin at varying times of day and vary in duration from approximately 19 to approximately 26 hours . A Paksa ( also Pakṣa ) or lunar fortnight consists of 15
tithis . A Māsa or lunar month ( approximately 29.5 days ) is divided into 2 Pakṣa s : the one between new moon and full moon ( waxing ) is called gaura (
bright ) or Śukla Pakṣa ; the one between full moon and new moon ( waning ) Kṛiṣhṇa ( dark ) or Vadhya Pakṣa A Ṛitu ( or season ) is 2 Māsa An Ayana is 3 Ṛitus
A year is two Ayanas ( 1 ) Months of the Nepali Bikram Samvat : In North India India the Vikram samvat starts from Chaitra . No .
</item 20>
=== END ITEM id=706c26474e9668e0 ===

=== ITEM id=053d90f61c08ee63 ===
Gold sentences and facts:
Sentence 0: Mulled wine is a beverage usually made with red wine along with various mulling spices and sometimes raisins.
  Fact 0.0: Mulled wine is a beverage.
  Fact 0.1: Mulled wine is usually made with red wine.
  Fact 0.2: Mulled wine is usually made with various mulling spices.
  Fact 0.3: Mulled wine is sometimes made with raisins.
Sentence 1:  It is served hot or warm and is alcoholic, although there are non-alcoholic versions of mulled wine.
  Fact 1.0: Mulled wine is served hot or warm.
  Fact 1.1: Mulled wine is alcoholic.
  Fact 1.2: There are non-alcoholic versions of mulled wine.
Sentence 2: Blue Lagoon is a popular summer cocktail featuring blue Curaçao.
  Fact 2.0: Blue Lagoon is a popular summer cocktail.
  Fact 2.1: Blue Lagoon features blue Curaçao.

Retrieved items:
<item 1>
Blue Lagoon (cocktail)
Blue Lagoon is a popular summer cocktail featuring blue Curaçao.
</item 1>

<item 2>
Floc de Gascogne
The Floc de Gascogne is a regional apéritif from the Côtes de Gascogne and Armagnac regions of Sud-Ouest wine region of France.

 It is a "vin de liqueur" fortified with armagnac, the local brandy.

 It has had "Appellation d'origine contrôlée" status since 1990.
</item 2>

<item 3>
Return to the Blue Lagoon
Return to the Blue Lagoon is a 1991 American romance and adventure film starring Milla Jovovich and Brian Krause, produced and directed by William A. Graham.

 The film is a sequel to "The Blue Lagoon" (1980).

 The screenplay by Leslie Stevens was based on the novel "The Garden of God" by Henry De Vere Stacpoole.

 The original music score was composed by Basil Poledouris.

 The film's closing theme song "A World of Our Own" is performed by Surface featuring Bernard Jackson.

 The music was written by Barry Mann, and the lyrics were written by Cynthia Weil.
</item 3>

<item 4>
The material surveys wildlife and ecological traits, including butterflies, moths, birds, ticks, orchids, and Cretaceous herbivores; restaurant chains spanning
global fast food and regional cuisines; and hot sauces from Valentina and Tabasco to Puerto Rican pique. It also covers apple dumplings, mulling spices, Finnish
Christmas traditions, and cocktails such as Flaming Volcano and Blue Lagoon, noting the spectacle of flaming drinks.
</item 4>

<item 5>
Flaming volcano
The flaming volcano is a large tropical group cocktail made of rum, brandy, pineapple juice, orange juice, almond syrup, and sometimes other ingredients.

 It is usually a multi-user drink, served to a group in a special, ritual vessel known as a volcano bowl, which is a decorative ceramic bowl (typically of about
32 USoz capacity) designed with a rising central hub feature usually resembling a crude volcano cone.

 The cone includes a second, much smaller central pit or "crater" which is partially filled with rum or other flammable high-alcohol liquor.

 The "crater" liquor is then ignited, creating a mild volcanic ambience with its central blue flame.
</item 5>

<item 6>
Volcano bowl
Volcano bowls are ceramic drinkware originally associated with mid-20th century American tiki bars and tropical-themed restaurants.

 Drinks served in volcano bowls are typically rum-based, mixed with tropical fruit juices and other liquors such as brandy, vodka, and triple sec, and garnished
with fruit.

 The Flaming Volcano cocktail is especially associated with this drinkware.
</item 6>

<item 7>
Oz and Hugh Drink to Christmas
Oz and Hugh Drink to Christmas is a BBC television programme in which wine personality Oz Clarke and comedian Hugh Dennis travel through Britain to sample a
wide array of seasonal Christmas beverages, including whisky, winter ales, mulled wine, wassail, sloe gin, Buck's Fizz, Port wine and Sherry.

 Upon its 20 December 2009 broadcast on BBC Two, it had a viewership of approximately 2.4 million with an audience share of 9%.
</item 7>

<item 8>
Feuerzangenbowle
Feuerzangenbowle (] ) is a traditional German alcoholic drink for which a rum-soaked sugarloaf is set on fire and drips into mulled wine.

 It is often part of a Christmas or New Year's Eve tradition.

 The name translates literally to "fire-tongs punch".
</item 8>

<item 9>
Apple-Kneel
The Apple-Kneel is a cocktail.

 It consists of three shots, two Sourz Apple and one Cherry Brandy.

 Each shot is taken from an average shot glass which is around 1.5 ounces (roughly 45 ml).

 Firstly, you put two shots of Sourz Apple into a glass and then put in one shot of Cherry Brandy in and mix.

 It is customary to sip this cocktail.

 It can be served 'neat' or 'on the rocks'.
</item 9>

<item 10>
The Blue Lagoon (novel)
The Blue Lagoon is a romance novel written by Henry De Vere Stacpoole and was first published by T. Fisher Unwin in 1908.

 It is the first novel of the "Blue Lagoon" trilogy, which also includes "The Garden of God" (1923) and "The Gates of Morning" (1925).

 The novel has inspired several film adaptations, most notably "The Blue Lagoon" starring Brooke Shields as Emmeline and Christopher Atkins as Richard ("Dicky"
in the book).
</item 10>

<item 11>
The entries cover foods, drinks, customs, and folklore. Apple dumplings are baked pastry-wrapped apples; mulling spices flavor warm seasonal drinks such as
mulled wine and Finnish glögi. Cocktails include Flaming Volcano (a rum-and-brandy tropical group drink served in an ignited volcano bowl), Flaming Doctor
Pepper, Apple-Kneel, and Blue Lagoon; flaming drinks use lit high-proof alcohol for spectacle or flavor. Other topics include Finland’s Christmas feast, the
fire
</item 11>

<item 12>
The entries describe Hawaiian muumuus, formal floral or subdued dresses also popular for maternity wear; Santería, an Afro-Caribbean Yoruba-influenced religion
syncretized with Catholicism; Scanian spit-cake and dialect; and Vanniyar origins and traditional military role. They survey folklore and traditions worldwide:
Scandinavian spirits, selkies, Pukwudgies, Hawaiian Nightmarchers, Okinawan shisa, Taiwanese Ba Jia Jiang, Bulgarian
</item 12>

<item 13>
Mulled wine
Mulled wine is a beverage usually made with red wine along with various mulling spices and sometimes raisins.

 It is served hot or warm and is alcoholic, although there are non-alcoholic versions of mulled wine.

 It is a traditional drink during winter, especially around Christmas.
</item 13>

<item 14>
Mulling spices
Mulling spices is a spice mixture used in drink recipes.

 The spices are usually used to spice hot apple cider, mulled wine, wassail, and other drinks (such as juices) during the autumn or winter.

 A "mulled" drink is a drink which has been prepared with these spices (usually through heating the drink in a pot with mulling spices and then straining).

 Mulling spices may also be added to the brewing process to make spiced beer.
</item 14>

<item 15>
Blue Lagoon Local Nature Reserve
The Blue Lagoon Local Nature Reserve is a Local Nature Reserve in Bletchley, Milton Keynes in Buckinghamshire, United Kingdom.

 The Blue Lagoon is the only Local Nature Reserve in the Borough of Milton Keynes.

 The diverse habitat, including shallow and deep water, grassland, scrubland and woodland, hosts an abundance of fauna and flora.

 The Blue Lagoon is also extensively used as a recreational facility.
</item 15>

<item 16>
Salty liquorice
Salty liquorice, also known as salmiak or salmiakki (in Finland), is a variety of liquorice flavoured with ammonium chloride, common in the Nordic countries,
the Netherlands, and northern Germany.

 Ammonium chloride gives salty liquorice an astringent, salty taste (hence the name), which has been described as "tongue-numbing" and "almost-stinging".

 Salty liquorice is an acquired taste and people not familiar with ammonium chloride might find the taste physically overwhelming and unlikeable.

 Salty liquorice candies are almost always black or very dark brown and can range from very soft to very hard and may be brittle.

 The other colours used are white and variants of grey.

 Salty liquorice is also used as a flavouring in other products, such as ice creams and alcoholic beverages.
</item 16>

<item 17>
The entries survey European films and music drama, 1913–1961. Swedish director Mauritz Stiller’s works include *The Blizzard* (a student saves his family
estate), *Erotikon* (a professor’s wife attracts suitors), and *The Saga of Gösta Berling*, Greta Garbo’s breakout film. Hungarian director Béla Gaál made
comedies including *The Dream Car*. Other highlights: *Triumph of the Will*, Riefenstahl’s
</item 17>

<item 18>
Blue Lagoon: The Awakening
Blue Lagoon: The Awakening is a 2012 American made-for-television film that premiered on Lifetime on June 16, 2012.

 Indiana Evans and Brenton Thwaites star in the film, which is based on the novel "The Blue Lagoon" and its previous film adaptations.

 Christopher Atkins, the male lead of the 1980 film "The Blue Lagoon", also appears in the film.
</item 18>

<item 19>
Joulupöytä
Joulupöytä (translated "Yule table") is the traditional assortment of foods served at Christmas in Finland, similar to the Swedish julbord.

 It contains many different dishes, most of them typical for the season.

 The main dish is usually a large Christmas ham, which is eaten with mustard or bread along with the other dishes.

 Fish is also served (often lutefisk and gravlax), and the ham is served with "laatikko"s, casseroles made with swede, potato and carrot, occasionally liver.

 The traditional Christmas beverage is either alcoholic or non-alcoholic mulled wine ("glögi" in Finnish).
</item 19>

<item 20>
Flaming beverage
Flaming beverages include cocktails and other mixed drinks that contain flammable, high-proof alcohol, which is ignited prior to consumption.

 The alcohol may be an integral part of the drink, or it may be floated as a thin layer across the top of the drink.

 The flames are mostly for dramatic flair.

 However, in combination with certain ingredients, the flavor of the drink is altered.

 Some flavors are enhanced, and it may impart a toasted flavor to some drinks.
</item 20>
=== END ITEM id=053d90f61c08ee63 ===

=== ITEM id=eed49d3a566f09ba ===
Gold sentences and facts:
Sentence 0: This Academy Awards ceremony is notable for Peter Finch becoming the first posthumous winner of an Oscar for acting , a feat matched only by fellow Australian Heath Ledger 32 years later ; Finch had suffered a fatal heart attack in mid-January . Beatrice Straight set another record by becoming the actor with the shortest performance ever in a film to win an acting Oscar , with only five minutes and two seconds of screen - time in Network . Network , along with All the President 's Men , were the two biggest champs of the ceremony with four Oscars each , but Best Picture and Best Director ultimately went to Rocky .
  Fact 0.0: This Academy Awards ceremony is notable for Peter Finch becoming the first posthumous winner of an Oscar for acting.
  Fact 0.1: Peter Finch's posthumous acting Oscar was matched only by fellow Australian Heath Ledger, 32 years later.
  Fact 0.2: Peter Finch had suffered a fatal heart attack in mid-January.
  Fact 0.3: Beatrice Straight set a record as the actor with the shortest performance ever in a film to win an acting Oscar.
  Fact 0.4: Beatrice Straight's performance in Network had only five minutes and two seconds of screen time.
  Fact 0.5: Beatrice Straight won an acting Oscar for her performance in Network.
  Fact 0.6: Network and All the President's Men were the two biggest winners of the ceremony.
  Fact 0.7: Network won four Oscars.
  Fact 0.8: All the President's Men won four Oscars.
  Fact 0.9: Best Picture and Best Director ultimately went to Rocky.

Retrieved items:
<item 1>
The Deer Hunter
and most controversial , major theatrical films to be critical of the American involvement in Vietnam following 1975 when the war officially ended . While the
film opened the same year as Hal Ashby 's Coming Home , Sidney Furie 's The Boys in Company C , and Ted Post 's Go Tell the Spartans , it was the first film
about Vietnam to reach a wide audience and critical acclaim , culminating in the winning of the Oscar for Best Picture .
</item 1>

<item 2>
Summer of '42
On this point , Raucher said in May 2002 that his ten percent of the gross , in addition to royalties from book sales , `` has paid bills ever since . '' As
well as being a commercial success , Summer of ' 42 also received rave critical reviews . It went on to be nominated for over a dozen awards , including Golden
Globe Awards for `` Best Motion Picture -- Drama '' and `` Best Director '' , and five Academy Award nominations for Best Original Music Score , Best
Cinematography , Best Editing , Best Writing - Story and Best Screenplay . Ultimately , the film won two awards : the 1972 44th Academy Awards Oscar for
Original Dramatic Score , and the 1971 BAFTA Anthony Asquith Award for Film Music , both to Michel Legrand . It counted among its fans Stanley Kubrick , who had
the film play on a television in a scene in The Shining .
</item 2>

<item 3>
49th Academy Awards
producers John G. Avildsen -- Rocky Alan J. Pakula -- All the President 's Men Ingmar Bergman -- Face to Face Sidney Lumet -- Network Lina Wertmüller -- Seven
Beauties Best Actor Best Actress Peter Finch -- Network as Howard Beale Robert De Niro -- Taxi Driver as Travis Bickle Giancarlo Giannini -- Seven Beauties as
Pasqualino William Holden -- Network as Max Schumacher Sylvester Stallone -- Rocky as Rocky Balboa Faye Dunaway -- Network as Diana Christensen Marie -
Christine Barrault -- Cousin Cousine as Marthe Talia Shire -- Rocky as Adriana Pennino Sissy Spacek -- Carrie as Carrie White Liv Ullmann -- Face to Face as
Jenny Isaksson Best Supporting Actor Best Supporting Actress Jason Robards -- All the President 's Men as Ben Bradlee Ned Beatty -- Network as Arthur Jensen
Burgess Meredith -- Rocky as `` Mickey '' Goldmill Laurence Olivier -- Marathon Man as Dr.
</item 3>

<item 4>
Gerald Ford
Buckley Ronald Reagan Harold Stassen Third party and independent candidates American Party Nominee Thomas J. Anderson American Independent Party Nominee Lester
Maddox Communist Party Nominee Gus Hall VP nominee Jarvis Tyner Libertarian Party Nominee Roger MacBride VP nominee David Bergland People 's Party Nominee
Margaret Wright VP nominee Benjamin Spock Prohibition Party Nominee Ben Bubar VP nominee Earl Dodge Socialist Workers Party Nominee Peter Camejo VP nominee
Willie Mae Reid U.S. Labor Party Nominee Lyndon LaRouche Other 1976 elections : House Senate Gubernatorial Theodore Roosevelt Award winners 1967 : Eisenhower
1968 : Saltonstall 1969 : White 1970 : Hovde 1971 : Kraft Jr . 1972 : Holland 1973 : Bradley 1974 : Owens 1975 : Ford 1976 : Hamilton 1977 : Bradley 1978 :
Zornow 1979 : Chandler 1980 : Cooley 1981 : Linkletter 1982 : Cosby 1983 : Palmer 1984 : Lawrence 1985 : Fleming 1986 : Bush 1987 : Zable 1988 : Not presented
1989 : Ebert 1990 :
</item 4>

<item 5>
49th Academy Awards
Christian Szell Burt Young -- Rocky as Paulie Pennino Beatrice Straight -- Network as Louise Schumacher Jane Alexander -- All the President 's Men as Judy
Graham Hoback Jodie Foster -- Taxi Driver as Iris Steensma Lee Grant -- Voyage of the Damned as Lillian Rosen Piper Laurie -- Carrie as Margaret White Best
Screenplay Written Directly for the Screen Best Screenplay Based on Material from Another Medium Network -- Paddy Chayefsky Cousin Cousine -- Jean - Charles
Tacchella and Danièle Thompson The Front -- Walter Bernstein Rocky -- Sylvester Stallone Seven Beauties -- Lina Wertmüller All the President 's Men -- William
Goldman based on the book by Carl Bernstein and Bob Woodward Bound for Glory -- Robert Getchell based on the book by Woody Guthrie Fellini 's Casanova --
Federico Fellini and Bernardino Zapponi based on the autobiography Histoire de ma vie by Giacomo Casanova The Seven - Per - Cent Solution -- Nicholas Meyer
based on his novel Voyage of the Damned -- David Butler and Steve Shagan based on the book by Gordon Thomas and Max Morgan Witts Best Documentary Feature Best
Documentary Short Subject Harlan County , USA -- Barbara
</item 5>

<item 6>
49th Academy Awards
USA -- Barbara Kopple Hollywood on Trial -- David Helpern Off the Edge -- Michael Firth People of the Wind -- Anthony Howarth and David Koff Volcano : An
Inquiry into the Life and Death of Malcolm Lowry -- Donald Brittain and John Kramer Number Our Days -- Lynne Littman and Barbara Myerhoff American Shoeshine
Blackwood The End of the Road Universe Best Live Action Short Film Best Animated Short Film In the Region of Ice -- Peter Werner Kudzu -- Marjorie Anne Short
The Morning Spider -- Julian Chagrin and Claude Chagrin Nightlife -- Claire Wilbur and Robin Lehman Number One -- Dyan Cannon and Vince Cannon Leisure --
Suzanne Baker Dedalo -- Manfredo Manfredi The Street -- Caroline Leaf and Guy Glover Best Original Score Best Original Song Score or Adaptation Score The Omen
-- Jerry Goldsmith Obsession -- Bernard Herrmann ( posthumous nomination ) The Outlaw Josey Wales -- Jerry Fielding Taxi Driver -- Bernard Herrmann ( posthumous
nomination ) Voyage of the Damned -- Lalo Schifrin Bound for Glory -- Leonard Rosenman Bugsy Malone -- Paul Williams A Star Is Born -- Roger Kellaway Best
Original Song Best Sound ``
</item 6>

<item 7>
The Deer Hunter
In addition , the film was nominated in four other categories : Best Actor in a Leading Role -- Robert De Niro ( lost to Jon Voight for Coming Home ) Best
Actress in a Supporting Role -- Meryl Streep ( lost to Maggie Smith for California Suite ) Best Cinematography -- Vilmos Zsigmond ( lost to Néstor Almendros for
Days of Heaven ) Best Writing , Screenplay Written Directly for the Screen -- Michael Cimino , Deric Washburn , Louis Garfinkle and Quinn Redeker ( lost to
Robert C. Jones , Waldo Salt and Nancy Dowd for Coming Home ) Golden globes ( edit ) Cimino won the film 's only Golden Globe Award for Best Director . Other
nominations the film included Best Motion Picture -- Drama , De Niro for Best Motion Picture Actor -- Drama , Walken for Best Motion Picture Actor in a
Supporting Role , Streep for Best Motion Picture Actress in a Supporting Role , and Washburn for Best Screenplay -- Motion Picture . Complete list of awards (
edit ) Award Recipients and nominees Result 51st Academy Awards Academy Award for Best Picture Barry Spikings , Michael Deeley ,
</item 7>

<item 8>
49th Academy Awards
The two events conflicted again five years later in 1982 . Contents ( hide ) 1 Winners and nominees 1.1 Special Achievement Award 1.2 Irving G. Thalberg
Memorial Award 1.3 Multiple nominations and awards 2 Presenters and performers 2.1 Presenters 2.2 Performers 3 See also 4 References Winners and Nominees ( edit
) Peter Finch , Best Actor winner Faye Dunaway , Best Actress winner Jason Robards , Best Supporting Actor winner Beatrice Straight , Best Supporting Actress
winner Winners are listed first , highlighted in boldface and indicated with a double dagger ( ) . Best Picture Best Director Rocky -- Robert Chartoff and Irwin
Winkler , producers All the President 's Men -- Walter Coblenz , producer Bound for Glory -- Robert F. Blumofe and Harold Leventhal , producers Network --
Howard Gottfried , producer Taxi Driver -- Julia Phillips and Michael Phillips , producers John G. Avildsen -- Rocky Alan J.
</item 8>

<item 9>
49th Academy Awards
Lillian Lillian Hellman Presenter of the Documentary Awards Diamond , Neil Neil Diamond Presenter of the award for Best Original Song Mailer , Norman Norman
Mailer Presenter of the Writing Awards Moreau , Jeanne Jeanne Moreau Presenter of the award for Best Director Dobson , Tamara Tamara Dobson Presenter of the
award for Best Costume Design Ullmann , Liv Liv Ullmann Presenter of the award for Best Actor Fletcher , Louise Louise Fletcher Presenter of the award for Best
Actress Nicholson , Jack Jack Nicholson Presenter of the award for Best Picture Performers ( edit ) Name Role Performed Conti , Bill Bill Conti Musical arranger
and conductor Orchestral Ann - Margret , Ann - Margret Performer `` Magic Circle ( It All Started in Someone 's Head ) `` Albert , Edward Edward Albert
Performer `` A World That Never Was '' from Half a House Vereen , Ben Ben Vereen Performer `` Gonna Fly Now '' from Rocky Jones , Tom Tom Jones Performer ``
Come to Me '' from The Pink Panther Strikes Again Vivante , Tony Tony Vivante Performer `` Ave Satani '' from The Omen Streisand ,
</item 9>

<item 10>
49th Academy Awards
Hank Hank Simms Announcer of the 49th annual Academy Awards Mirisch , Walter Walter Mirisch ( AMPAS President ) Gave opening remarks welcoming guests to the
awards ceremony Chase , Chevy Chevy Chase Explains the voting rules to the public O'Neal , Tatum Tatum O'Neal Presenter of the award for Best Supporting Actor
Feldman , Marty Marty Feldman Presenter of the Short Films Awards Scheider , Roy Roy Scheider Presenter of the Special Achievement Award Keller , Marthe Marthe
Keller Presenter of the award for Best Art Direction Ali , Muhammad Muhammad Ali Sylvester Stallone Presenters of the award for Best Supporting Actress Holden ,
William William Holden Presenter of the award for Best Film Editing Skelton , Red Red Skelton Presenter of the award for Best Sound Tyson , Cicely Cicely Tyson
Presenter of the Irving G. Thalberg Memorial Award to Pandro S. Berman Sutherland , Donald Donald Sutherland Presenter of the award for Best Cinematography
Bailey , Pearl Pearl Bailey Presenter of the award for Best Foreign Language Film Ann - Margret Presenter of the Music Awards Hellman , Lillian Lillian Hellman
Presenter of the Documentary Awards Diamond ,
</item 10>
=== END ITEM id=eed49d3a566f09ba ===
