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

=== ITEM id=589791e8b1bc822f ===
Gold sentences and facts:
Sentence 0: The centerpiece of contemporary Thanksgiving in the United States and Canada is a large meal , generally centered on a large roasted turkey . It is served with a variety of side dishes which vary from traditional dishes such as mashed potatoes , stuffing , and cranberry sauce , to ones that reflect regional or cultural heritage . The majority of the dishes in the traditional American version of Thanksgiving dinner are made from foods native to the New World , as according to tradition the Pilgrims received these foods , or learned how to grow them , from the Native Americans . Thanksgiving dinner is the largest eating event in the United States ; people eat more on Thanksgiving than on any other day of the year .
  Fact 0.0: The centerpiece of contemporary Thanksgiving in the United States and Canada is a large meal.
  Fact 0.1: The large meal is generally centered on a large roasted turkey.
  Fact 0.2: The large meal is served with a variety of side dishes.
  Fact 0.3: The side dishes vary from traditional dishes such as mashed potatoes, stuffing, and cranberry sauce.
  Fact 0.4: The side dishes vary to ones that reflect regional or cultural heritage.
  Fact 0.5: The majority of the dishes in the traditional American version of Thanksgiving dinner are made from foods native to the New World.
  Fact 0.6: According to tradition, the Pilgrims received these foods, or learned how to grow them, from the Native Americans.
  Fact 0.7: Thanksgiving dinner is the largest eating event in the United States.
  Fact 0.8: People eat more on Thanksgiving than on any other day of the year.

Retrieved items:
<item 1>
Mayflower
and Little James passengers Plymouth Rock The Mayflower Society Mayflower House Museum Pilgrim Hall Museum Mayflower II Harwich Mayflower Project National
Monument to the Forefathers Pilgrim Monument Thanksgiving History and traditions Canada Samuel de Champlain Martin Frobisher Halifax First Nations United States
Pilgrims Mayflower Plymouth Colony Plymouth , Massachusetts Plymouth Rock Native Americans Samoset Squanto Wampanoag Cornucopia National Thanksgiving
Proclamation Franksgiving National Thanksgiving Turkey Presentation William Penn Sarah Josepha Hale Blackout Wednesday Abraham Lincoln Mourt 's Relation Cuisine
Thanksgiving dinner Turkey Deep - fried Tofurkey Stuffing Gravy Butternut squash Apple cider Hazelnuts Cranberry sauce Carrots Mashed potatoes Sweet potatoes
Acorn squash Yams Corn Green bean casserole Apple pie Pumpkin pie Pecan pie Sweet potato pie Tamale Songs `` Alice 's Restaurant '' `` Bless This House '' ``
Bringing In the Sheaves '' `` Come , Ye Thankful People , Come '' `` For the Beauty of the Earth '' `` Jingle Bells '' `` Let All Things Now Living '' `` Now
Thank We All Our God '' `` Over the River and Through the Wood '' `` Simple Gifts '' `` The Thanksgiving Song '' `` We Gather Together '' `` We Plough the
Fields
</item 1>

<item 2>
Thanksgiving dinner
New York Magazine . Retrieved 2010 - 11 - 24 . Jump up ^ Wang , Frances Kai - Hwa ( November 22 , 2009 ) . `` Creating our own multicultural Thanksgiving
traditions '' . AnnArbor.com . Retrieved 2010 - 11 - 24 . Jump up ^ Bo ( November 19 , 2007 ) . `` The Day the Lees discovered Thanksgiving '' . 8Asians.com .
Retrieved 2010 - 11 - 24 . Jump up ^ Scee , Timothy ( October 4 , 2013 ) . Hanukkah Falls on Thanksgiving for the First Time Since 19th Century . Newzjunky.com
. Retrieved October 6 , 2013 . Thanksgiving History and traditions Canada Samuel de Champlain Martin Frobisher Halifax First Nations United States Pilgrims
Mayflower Plymouth Colony Plymouth ,
</item 2>

<item 3>
Thanksgiving dinner
Spirits or cocktails sometimes may be served before the main meal . On the dinner table , unfermented apple cider ( still or sparkling ) or wine are often
served . Pitchers of sweet tea can often be found on Southern tables . Beaujolais nouveau is sometimes served , and the beverage has been marketed as a
Thanksgiving drink since the producers of the wine ( which is made available only for a short window each year ) set the annual release date to be one week
before Thanksgiving beginning in 1985 . See also ( edit ) List of dining events References ( edit ) Wikimedia Commons has media related to Thanksgiving dinner .
Jump up ^ History.com Staff ( 2009 ) , `` History of Thanksgiving '' , History , A + E Networks , archived from the original on January 21 , 2018 , retrieved
November 12 , 2017 Jump up ^ Sifton , Sam ( November 15 , 2016 ) , `` The American Thanksgiving '' , New York Times , retrieved November 12 , 2017 Jump up ^
Dickson , James G. ( 1992 ) . The Wild Turkey : Biology and Management . National Wild Turkey Federation .
</item 3>

<item 4>
Thanksgiving dinner
It is not unheard of for Mexican Americans to serve their turkey with mole and roasted corn . In Puerto Rico , the Thanksgiving meal is completed with arroz con
gandules ( rice with pigeon peas ) or arroz con maiz ( rice with corn ) , pasteles ( root tamales ) stuffed with turkey , pumpkin - coconut crème caramel , corn
bread with longaniza , potato salad , roasted white sweet potatoes and Spanish sparkling hard cider . Turkey in Puerto Rico is stuffed with mofongo . Cuban -
Americans traditionally serve the turkey alongside a small roasted pork and include white rice and black beans or kidney beans . Vegetarians or vegans have been
known to serve alternative entree centerpieces such as a large vegetable pie or a stuffed and baked pumpkin or tofu substitutes . Many Midwesterners ( such as
Minnesotans ) of Norwegian or Scandinavian descent set the table with lefse . Beverages ( edit ) The beverages at Thanksgiving can vary as much as the side
dishes , often depending on who is present at the table and their tastes . Spirits or cocktails sometimes may be served before the main meal .
</item 4>

<item 5>
Mayflower
`` Simple Gifts '' `` The Thanksgiving Song '' `` We Gather Together '' `` We Plough the Fields and Scatter '' Associated events Cultural Christmas and holiday
season Harvest festivals Thanksgiving in film Thanksgiving television specials Winter festivals Lighting of the Macy 's Great Tree World 's Largest Disco Black
Friday Parades Novant Health ( Charlotte ) McDonald 's ( Chicago ) America 's ( Detroit ) Oktoberfest ( Kitchener - Waterloo ) Hollywood Christmas ( Los Angeles
) Macy 's ( New York City ) 6abc - Dunkin ' Donuts ( Philadelphia ) Celebrate the Season ( Pittsburgh ) America 's Hometown ( Plymouth ) Protests National Day
of Mourning Unthanksgiving Day Buy Nothing Day Sports Football NFL on Thanksgiving Day CFL Thanksgiving Classic English -- Latin rivalry Missouri Turkey Day
Game Turkey Day Classic Basketball AdvoCare Invitational Battle 4 Atlantis Wooden Legacy Maui Invitational Tournament Turkey Trots Atlanta Marathon Berwick Run
for the Diamonds Buffalo Turkey Trot Dallas Turkey Trot Feaster Five Road Race Manchester Road Race Others National Dog Show Pumpkin chucking Turkey bowling
Turkey Night Grand Prix Retrieved from `` https://en.wikipedia.org/w/index.
</item 5>

<item 6>
Thanksgiving dinner
Massachusetts Plymouth Rock Native Americans Samoset Squanto Wampanoag Cornucopia National Thanksgiving Proclamation Franksgiving National Thanksgiving Turkey
Presentation William Penn Sarah Josepha Hale Blackout Wednesday Abraham Lincoln Mourt 's Relation Cuisine Thanksgiving dinner Turkey Deep - fried Tofurkey
Stuffing Gravy Butternut squash Apple cider Hazelnuts Cranberry sauce Carrots Mashed potatoes Sweet potatoes Acorn squash Yams Corn Green bean casserole Apple
pie Pumpkin pie Pecan pie Sweet potato pie Tamale Songs `` Alice 's Restaurant '' `` Bless This House '' `` Bringing In the Sheaves '' `` Come , Ye Thankful
People , Come '' `` For the Beauty of the Earth '' `` Jingle Bells '' `` Let All Things Now Living '' `` Now Thank We All Our God '' `` Over the River and
Through the Wood '' `` Simple Gifts '' `` The Thanksgiving Song '' `` We Gather Together '' `` We Plough the Fields and Scatter '' Associated events Cultural
Christmas and holiday season Harvest festivals Thanksgiving in film Thanksgiving television specials Winter festivals Lighting of the Macy 's Great Tree World
's Largest Disco Black Friday Parades Novant Health ( Charlotte ) McDonald 's ( Chicago ) America 's ( Detroit ) Oktoberfest ( Kitchener - Waterloo
</item 6>

<item 7>
Public holidays in the United States
October 8 -- 14 ( floating Monday ) Columbus Day 8 % 13 -- 16 % Honors Christopher Columbus , the first European to land in mainland Americas after Leif Erikson
. In Berkeley , CA this day is observed as Indigenous People 's Day , in honor of the Native Americans who lived in the Americas long before Columbus ``
discovered '' the area . November 11 ( fixed ) Veterans Day 43 % 16 -- 21 % Honors all veterans of the United States armed forces . It is observed on November
11 to recall the end of World War I on that date in 1918 ( major hostilities of World War I were formally ended at the 11th hour ( GMT + 1 ) of the 11th day of
the 11th month of 1918 when the Armistice with Germany went into effect ) . November 22 -- 28 ( floating Thursday ) Thanksgiving Day 87 % 97 % Traditionally
celebrates the giving of thanks for the autumn harvest . Traditionally includes the sharing of a turkey dinner .
</item 7>

<item 8>
Thanksgiving dinner
( Pumpkin pie was forbidden because it contained eggs . ) The National Poultry and Egg Board furiously lobbied the President to cease promoting the plan ; it
culminated in a truce at the National Thanksgiving Turkey Presentation shortly before Thanksgiving . Turkey was no longer forbidden , but Eggless Thursdays
remained for the rest of the year , meaning no pumpkin pie was served at the White House dinner that year . Turkey ( edit ) Oven roasted turkey Turkey is the
most common main dish of a Thanksgiving dinner , to the point where Thanksgiving is sometimes colloquially called `` Turkey Day . '' In 2006 , American turkey
growers were expected to raise 270 million turkeys , to be processed into five billion pounds of turkey meat valued at almost $8 billion , with one third of all
turkey consumption occurring in the Thanksgiving - Christmas season , and a per capita consumption of almost 18 pounds ( 8.2 kg ) . The Broad Breasted White
turkey is particularly bred for Thanksgiving dinner and similar large feasts ; its large size ( specimens can grow to over 40 pounds ) and meat content make it
ideal for such situations , although the breed must be artificially bred and suffers from health problems due to its size .
</item 8>

<item 9>
Thanksgiving dinner
Contents ( hide ) 1 Historical menus 2 Turkey 3 Alternatives to turkey 4 Side dishes 5 Beverages 6 See also 7 References Historical menus ( edit ) 1943
Thanksgiving Day dinner menu from USS Wake Island ( CVE - 65 ) According to what traditionally is known as `` The First Thanksgiving , '' the 1621 feast between
the Pilgrims and the Wampanoag at Plymouth Colony contained waterfowl , venison , ham , lobster , clams , berries , fruit , pumpkin , and squash . William
Bradford noted that , `` besides waterfowl , there was great store of wild turkeys , of which they took many . '' Many of the foods that were included in the
first feast ( except , notably , the seafood ) have since gone on to become staples of the modern Thanksgiving dinner . Early feasts of the Order of Good Cheer
, a French Canadian predecessor to the modern Thanksgiving , featured a potluck dinner with freshly - hunted fowl , game , and fish , hunted and shared by both
French Canadians and local natives . The use of the turkey in the US for Thanksgiving precedes Lincoln 's nationalization of the holiday in 1863 .
</item 9>

<item 10>
Thanksgiving dinner
Ham is often served alongside turkey in many non-traditional households . Goose and duck , foods which were traditional European centerpieces of Christmas
dinners before being displaced , are now sometimes served in place of the Thanksgiving turkey . Sometimes , fowl native to the region where the meal is taking
place is used ; for example , an article in Texas Monthly magazine suggested quail as the main dish for a Texan Thanksgiving feast . John Madden , who appeared
on television for the NFL Thanksgiving Day game from 1981 to 2001 , frequently advocated his fondness for the turducken , deboned turkey , duck and chicken
nested inside each other then cooked . In a few areas of the West Coast of the United States , Dungeness crab is common as an alternate main dish , as crab
season starts in early November . Similarly , Thanksgiving falls within deer hunting season in the Northeastern United States , which encourages the use of
venison as a centerpiece . Vegetarians or vegans may have a tofu , wheat gluten or lentil - based substitute ; or stuffed squash . In Alaskan villages , whale
meat is sometimes eaten.
</item 10>

<item 11>
Thanksgiving dinner
Copious leftovers are also common following the meal properly . Traditional Thanksgiving foods are sometimes specific to the day of riced potatoes , and
although some of the foods might be seen at any semi-formal meal in the United States , the meal often has something of a ritual or traditional quality . Many
Americans would say it is `` incomplete '' without cranberry sauce , stuffing or dressing , mashed potatoes and gravy , and brussels sprouts . Other commonly
served dishes include winter squash and sweet potatoes , the latter often prepared with sweeteners such as brown sugar , molasses , or marshmallows . Fresh ,
canned , or frozen corn is popular and green beans are frequently served ; in particular , green bean casserole , a product invented in 1955 by the Campbell
Soup Company to promote use of its cream of mushroom soup , has become a Thanksgiving standard . A fresh salad may be included , especially on the West Coast .
Bread rolls or biscuits and cornbread , especially in the South and parts of New England , are served . For dessert , various pies are usually served ,
particularly pumpkin pie , though apple pie , mincemeat pie , sweet potato pie , and pecan pie are often served as well .
</item 11>

<item 12>
Thanksgiving dinner
There are also regional differences as to the stuffing or dressing traditionally served with the turkey . The traditional version has bread cubes , sage , onion
and celery . Southerners generally make their dressing from cornbread , while those in other parts of the country make stuffing from white , wheat or rye bread
as the base . One or several of the following may be added to the dressing / stuffing : oysters , apples , chestnuts , raisins , and sausages or the turkey 's
giblets . Other dishes reflect the region or cultural background of those who have come together for the meal . For example , Sauerkraut ( among those in the
Mid-Atlantic ; especially Baltimore ) is sometimes served . Many African Americans and Southerners serve baked macaroni and cheese and collard greens , along
with chitterlings and sweet potato pie , while some Italian - Americans often have lasagne on the table and Ashkenazi Jews may serve noodle kugel , a sweet
dessert pudding . Other Jewish families may consume foods commonly associated with Hanukkah , such as latkes or a sufganiyah ; the two holidays are usually in
close proximity and on extremely rare occasions overlap .
</item 12>

<item 13>
Thanksgiving dinner
Most Thanksgiving turkeys are stuffed with a bread - based mixture and roasted . Sage is the traditional herb added to the stuffing , along with chopped celery
, carrots , and onions . Other ingredients , such as chopped chestnuts or other tree nuts , crumbled sausage or bacon , cranberries , raisins , or apples , may
be added to stuffing . If this mixture is prepared outside the bird , it may be known as dressing . Deep - fried turkey is rising in popularity due to its
shorter preparation time , but carries safety risks . The consumption of turkey on Thanksgiving is so ingrained in American culture that each year since 1947 ,
the National Turkey Federation has presented a live turkey to the President of the United States prior to each Thanksgiving . These turkeys were initially
slaughtered and eaten for the President 's Thanksgiving dinner ; since 1989 , the presented turkeys have typically been given a mock pardon to great fanfare and
sent to a park to live out the rest of their usually short natural lives . Alternatives to turkey ( edit ) Non-traditional foods other than turkey are sometimes
served as the main dish for a Thanksgiving dinner . Ham is often served alongside turkey in many non-traditional households .
</item 13>

<item 14>
Thanksgiving dinner
Louis Cajun Creole Lowcountry Texas Barbecue in Texas Tex - Mex Floribbean Southwest Western Ethnic American Chinese Greek American Soul food Native American
Pennsylvania Dutch Asian Indian American Italian American Tlingit List articles American foods American breads American cheeses American desserts American
regional and fusion cuisines American sandwiches Foods of the Southern United States Soul foods and dishes Miscellaneous Barbecue Christmas food Fast food
Retrieved from `` https://en.wikipedia.org/w/index.php?title=Thanksgiving_dinner&oldid=832688262 '' Categories : American cuisine Canadian cuisine Thanksgiving
Thanksgiving food Dinner Dining events Hidden categories : Use mdy dates from February 2013 All articles with unsourced statements Articles with unsourced
statements from November 2015 Articles with unsourced statements from November 2009 Commons category with page title different than on Wikidata Talk Contents
About Wikipedia Afrikaans Español Français Bahasa Indonesia Bahasa Melayu 中文 Edit links This page was last edited on 27 March 2018 , at 13 : 02 . Text is
available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and
Privacy Policy .
</item 14>

<item 15>
Thanksgiving dinner
F.L. Gillette , et al. , had the following menu : oysters on half shell , cream of chicken soup , fried smelts , sauce tartare , roast turkey , cranberry sauce
, mashed potatoes , baked squash , boiled onions , parsnip fritters , olives , chicken salad , venison pastry , pumpkin pie , mince pie , Charlotte russe ,
almond ice cream , lemon jelly , hickory nut cake , cheese , fruits and coffee . Sugar , among other food commodities , was rationed from 1942 to 1946 . In 1947
, as part of a voluntary rationing campaign , the Harry Truman Administration attempted to promote `` Poultryless Thursdays , '' discouraging Americans from
eating poultry or egg products on Thursdays . Because Thanksgiving is always on a Thursday , this meant that turkey and pumpkin pie , two Thanksgiving staples ,
were forbidden , not only for that holiday , but for Christmas and New Year 's Day as well , since those holidays landed on Thursday in 1947 . ( Pumpkin pie was
forbidden because it contained eggs . )
</item 15>

<item 16>
Thanksgiving dinner
In Alaskan villages , whale meat is sometimes eaten. Irish immigrants have been known to have prime rib of beef as their centerpiece since beef in Ireland was
once a rarity ; families would save up money for this dish to signify newfound prosperity and hope . In the United States , a globalist approach to Thanksgiving
has become common with the impact of immigration . Basic `` Thanksgiving '' ingredients , or the intent of the holiday , can be transformed to a variety of
dishes by using flavors , techniques , and traditions from their own cuisines . Others celebrate the holiday with a variety of dishes particularly when there is
a crowd to be fed , guest 's tastes vary and considering the financial means available . Side dishes ( edit ) A Thanksgiving meal in New England Green bean
casserole Many offerings are typically served alongside the main dish -- so many that , because of the amount of food , the Thanksgiving meal is sometimes
served midday or early afternoon to make time for all the eating , and preparation may begin at dawn or on days prior . Copious leftovers are also common
following the meal properly .
</item 16>

<item 17>
Thanksgiving dinner
McDonald 's ( Chicago ) America 's ( Detroit ) Oktoberfest ( Kitchener - Waterloo ) Hollywood Christmas ( Los Angeles ) Macy 's ( New York City ) 6abc - Dunkin
' Donuts ( Philadelphia ) Celebrate the Season ( Pittsburgh ) America 's Hometown ( Plymouth ) Protests National Day of Mourning Unthanksgiving Day Buy Nothing
Day Sports Football NFL on Thanksgiving Day CFL Thanksgiving Classic English -- Latin rivalry Missouri Turkey Day Game Turkey Day Classic Basketball AdvoCare
Invitational Battle 4 Atlantis Wooden Legacy Maui Invitational Tournament Turkey Trots Atlanta Marathon Berwick Run for the Diamonds Buffalo Turkey Trot Dallas
Turkey Trot Feaster Five Road Race Manchester Road Race Others National Dog Show Pumpkin chucking Turkey bowling Turkey Night Grand Prix Cuisine of the United
States Historical Cuisine of the Thirteen Colonies Thanksgiving dinner Regional List of regional dishes of the United States Allentown , Pennsylvania Appalachia
California Cincinnati Kentucky Hawaii Mid-Atlantic Midwestern Chicago New England New Jersey New Mexico New Orleans New York City Omaha Pacific Northwest
Philadelphia Puerto Rico Southern St.
</item 17>

<item 18>
Thanksgiving dinner
Alexander Hamilton proclaimed that no `` Citizen of the United States should refrain from turkey on Thanksgiving Day , '' and Benjamin Franklin had high regard
for the wild turkey as an American icon , but turkey was uncommon as Thanksgiving fare until after 1800 . By 1857 , turkey had become part of the traditional
dinner in New England . A Thanksgiving Day dinner served to the Civilian Conservation Corps in 1935 included : pickles , green olives , celery , roast turkey ,
oyster stew , cranberry sauce , giblet gravy , dressing , creamed asparagus tips , snowflake potatoes , baked carrots , hot rolls , fruit salad , mince meat pie
, fruit cake , candies , grapes , apples , clams , fish , and many other food harvests . French drip coffee , cigars and cigarettes . The White House Cook Book
, 1887 , by Mrs. F.L. Gillette , et al.
</item 18>

<item 19>
Thanksgiving dinner
The New York Times . Retrieved November 17 , 2017 . Jump up ^ Briggs , Mike ( July 17 , 2006 ) . `` Regional Farm Bill field hearing : Cape Girardeau , MO '' .
U.S. Senate Committee on Agriculture , Nutrition & Forestry . Jump up ^ Hart , Jay ( 2012 - 11 - 21 ) . `` Boom ! Catching up with John Madden to talk all
things ... turducken Shutdown Corner -- Yahoo Sports Canada '' . Ca.sports.yahoo.com . Retrieved 2014 - 02 - 13 . Jump up ^ D'Oro , Rachel ( November 17 , 2006
) . `` Alaskan Thanksgiving Feast : Whale Meat '' . Associated Press . Archived from the original on January 28 , 2018 . Retrieved January 28 , 2018 . Jump up ^
Duffy , Gillian ( November 4 , 2007 ) . `` The Globalist 's Thanksgiving '' . New York Magazine . Retrieved 2010 - 11 - 24 .
</item 19>

<item 20>
Thanksgiving dinner
Thanksgiving dinner - wikipedia Thanksgiving dinner Jump to : navigation , search ( Almost Traditional ) Thanksgiving Dinner The centerpiece of contemporary
Thanksgiving in the United States and Canada is a large meal , generally centered on a large roasted turkey . It is served with a variety of side dishes which
vary from traditional dishes such as mashed potatoes , stuffing , and cranberry sauce , to ones that reflect regional or cultural heritage . The majority of the
dishes in the traditional American version of Thanksgiving dinner are made from foods native to the New World , as according to tradition the Pilgrims received
these foods , or learned how to grow them , from the Native Americans . Thanksgiving dinner is the largest eating event in the United States ; people eat more
on Thanksgiving than on any other day of the year .
</item 20>
=== END ITEM id=589791e8b1bc822f ===

=== ITEM id=0dd80864df5cd8ef ===
Gold sentences and facts:
Sentence 0: Lion 's mane jellyfish Scientific classification Kingdom : Animalia Phylum : Cnidaria Class : Scyphozoa Order : Semaeostomeae Family : Cyaneidae Genus : Cyanea Species : C. capillata Binomial name Cyanea capillata ( Linnaeus , 1758 )
  Fact 0.0: The lion's mane jellyfish has the kingdom Animalia.
  Fact 0.1: The lion's mane jellyfish has the phylum Cnidaria.
  Fact 0.2: The lion's mane jellyfish has the class Scyphozoa.
  Fact 0.3: The lion's mane jellyfish has the order Semaeostomeae.
  Fact 0.4: The lion's mane jellyfish has the family Cyaneidae.
  Fact 0.5: The lion's mane jellyfish has the genus Cyanea.
  Fact 0.6: The lion's mane jellyfish has the species C. capillata.
  Fact 0.7: The binomial name of the lion's mane jellyfish is Cyanea capillata.
  Fact 0.8: The binomial name Cyanea capillata was given by Linnaeus in 1758.
Sentence 1: The lion 's mane jellyfish ( Cyanea capillata ) , also known as the giant jellyfish or the hair jelly , is the largest known species of jellyfish . Its range is confined to cold , boreal waters of the Arctic , northern Atlantic , and northern Pacific Oceans . It is common in the English Channel , Irish Sea , North Sea and in western Scandinavian waters south to Kattegat and Øresund . It may also drift in to the south - western part of the Baltic Sea ( where it can not breed due to the low salinity ) . Similar jellyfish -- which may be the same species -- are known to inhabit seas near Australia and New Zealand . The largest recorded specimen found washed up on the shore of Massachusetts Bay in 1870 , had a bell with a diameter of 2.3 metres ( 7 ft 6 in ) and tentacles 37.0 m ( 121.4 ft ) long . Lion 's mane jellyfish have been observed below 42 ° N latitude for some time in the larger bays of the east coast of the United States .
  Fact 1.0: The lion's mane jellyfish (Cyanea capillata) is also known as the giant jellyfish or the hair jelly.
  Fact 1.1: The lion's mane jellyfish is the largest known species of jellyfish.
  Fact 1.2: The range of the lion's mane jellyfish is confined to cold, boreal waters of the Arctic, northern Atlantic, and northern Pacific Oceans.
  Fact 1.3: The lion's mane jellyfish is common in the English Channel, Irish Sea, and North Sea.
  Fact 1.4: The lion's mane jellyfish is common in western Scandinavian waters south to Kattegat and Oresund.
  Fact 1.5: The lion's mane jellyfish may drift into the south-western part of the Baltic Sea.
  Fact 1.6: The lion's mane jellyfish cannot breed in the Baltic Sea due to the low salinity.
  Fact 1.7: Similar jellyfish, which may be the same species, are known to inhabit seas near Australia and New Zealand.
  Fact 1.8: The largest recorded specimen washed up on the shore of Massachusetts Bay in 1870.
  Fact 1.9: The largest recorded specimen had a bell with a diameter of 2.3 metres (7 ft 6 in).
  Fact 1.10: The largest recorded specimen had tentacles 37.0 m (121.4 ft) long.
  Fact 1.11: The lion's mane jellyfish has been observed below 42 degrees N latitude for some time.
  Fact 1.12: The lion's mane jellyfish has been observed in the larger bays of the east coast of the United States.

Retrieved items:
<item 1>
Lion's mane jellyfish
The individual ephyrae break off the stacks , where they eventually grow into the medusa stage and become full grown jellyfish . Sting and human contact ( edit
) Most encounters cause temporary pain and localized redness . In normal circumstances , and in healthy individuals , their stings are not known to be fatal .
Vinegar can be used to deactivate the nematocysts , but due to the large number of tentacles medical attention is recommended after exposure . There may be a
significant difference between touching a few tentacles with finger tips at a beach , compared to an accidental swimming into one . The initial sensation is
more strange than painful , it feels like swimming in to a bit warmer and somewhat effervescent water . Some minor pains will though soon follow . It 's not a
pleasant feeling , and especially not for children . Normally there is no real danger to humans ( with exception of people suffering from special allergy ) .
</item 1>

<item 2>
Lion's mane jellyfish
Polar Biol . doi : 10.1007 / s00300 - 015 - 1707 - y . Jump up ^ `` Lion 's Mane Jellyfish '' . Scubatravel.co.uk . Retrieved 2010 - 09 - 03 . Jump up ^
https://web.archive.org/web/20110108024017/http://www.typesofjellyfish.net/lions_mane_jellyfish/lions_mane_jellyfish.html Jump up ^ Kozloff , Eugene ( 2003 ) .
Seashore Life of the Northern Pacific Coast . University of Washington Press . pp. 54 , 56 ( 1983 edition ) . ISBN 0295960841 . Jump up ^ Point 6 at ^ Jump up
to : `` Lions Mane Jellyfish '' . Types Of Jellyfish . Archived from the original on 2011 - 01 - 08 . Retrieved 2010 - 09 - 03 .
</item 2>

<item 3>
Lion's mane jellyfish
redOrbit . Retrieved 2010 - 09 - 03 . Jump up ^ `` Lion 's Mane Jellyfish : Discovery Channel '' . Dsc.discovery.com. 2013 - 05 - 23 . Retrieved 2013 - 09 - 08
. Jump up ^ Glafira D. Kolbasova ; Arthur O. Zalevsky ; Azamat R. Gafurov ; Philipp O. Gusev ; Margarita A. Ezhova ; Anna A. Zheludkevich ; Olga P. Konovalova ;
Ksenia N. Kosobokova ; Nikita U. Kotlov ; Natalia O. Lanina ; Anna S. Lapashina ; Dmitry O. Medvedev ; Katerina S. Nosikova ; Ekaterina O. Nuzhdina ; Georgii A.
Bazykin ; Tatyana V. Neretina ( 2015 ) . `` A new species of Cyanea jellyfish sympatric to C. capillata in the White Sea '' . Polar Biol .
</item 3>

<item 4>
Lion's mane jellyfish
Behavior and reproduction ( edit ) Main article : Jellyfish § Life cycle Lion 's mane jellyfish swimming , side view Lion 's mane jellyfish remain mostly very
near the surface , at no more than 20 m depth . Their slow pulsations drive them forwards weakly , so they depend on ocean currents to travel great distances .
The jellyfish are most often spotted during the late summer and autumn , when they have grown to a large size and the currents begin to sweep them to shore .
Like other jellyfish , lion 's manes are capable of both sexual reproduction in the medusa stage and asexual reproduction in the polyp stage . Lion 's mane
jellyfish have four different stages in their year - long lifespan : a larval stage , a polyp stage , an ephyrae stage , and the medusa stage . The female
jellyfish carries its fertilized eggs in its tentacle , where the eggs grow into larva . When the larva are old enough , the female deposits them on a hard
surface , where the larva soon grow into polyps . The polyps begin to reproduce asexually , creating stacks of small creatures called ephyrae .
</item 4>

<item 5>
Lion's mane jellyfish
Retrieved 2010 - 09 - 03 . Jump up ^ Heaslip SG , Iverson SJ , Bowen WD , James MC ( 2012 ) Jellyfish Support High Energy Intake of Leatherback Sea Turtles (
Dermochelys coriacea ) : Video Evidence from Animal - Borne Cameras . PLoS ONE 7 ( 3 ) : e33259 . doi : 10.1371 / journal. pone. 0033259 Jump up ^ `` Giant
Jellyfish '' . Extremescience.com . Retrieved 2010 - 09 - 03 . Jump up ^ `` SCDNR -- Jelly fish '' . Dnr.sc.gov . Retrieved 2010 - 09 - 03 . Jump up ^ `` Open
ocean -- Jellyfish life cycle -- Te Ara Encyclopedia of New Zealand '' . Teara.govt.nz. 2009 - 03 - 02 . Retrieved 2010 - 09 - 03 . Jump up ^ `` Lion 's Mane
Jellyfish '' . Jellyfishfacts.net . Retrieved 2010 - 09 - 03 .
</item 5>

<item 6>
Lion's mane jellyfish
Two distinct taxa , however , occur together in at least the eastern North Atlantic , with the blue jellyfish ( Cyanea lamarckii Péron & Lesueur , 1810 )
differing in color ( blue , not red ) and smaller size ( 10 -- 20 cm diameter , rarely 35 cm ) . Populations in the western Pacific around Japan are sometimes
distinguished as Cyanea nozakii , or as a subspecies , C. c. nozakii . In 2015 , Russian researchers announced a possible sister species , Cyanea tzetlinii
found in the White Sea , but this has not yet been recognized by other authoritative databases such as WoRMS or ITIS . Description ( edit ) Lion 's mane
jellyfish ( Cyanea capillata ) are named for their showy , trailing tentacles reminiscent of a lion 's mane . They can vary greatly in size : although capable
of attaining a bell diameter of over 2 metres ( 6 ft 7 in ) , those found in lower latitudes are much smaller than their far northern counterparts , with a bell
about 50 centimetres ( 20 in ) in diameter .
</item 6>

<item 7>
Lion's mane jellyfish
The largest recorded specimen found washed up on the shore of Massachusetts Bay in 1870 , had a bell with a diameter of 2.3 metres ( 7 ft 6 in ) and tentacles
37.0 m ( 121.4 ft ) long . Lion 's mane jellyfish have been observed below 42 ° N latitude for some time in the larger bays of the east coast of the United
States . The lion 's mane jellyfish uses its stinging tentacles to capture , pull in and eat prey such as fish , sea creatures and smaller jellyfish . Contents
( hide ) 1 Taxonomy 2 Description 3 Ecology 4 Behavior and reproduction 5 Sting and human contact 6 In popular culture 7 Gallery 8 References 8.1 Other sources
9 External links Taxonomy ( edit ) Cyanea sp . The taxonomy of the Cyanea species is not fully agreed upon ; some zoologists have suggested that all species
within the genus should be treated as one .
</item 7>

<item 8>
Lion's mane jellyfish
This was later corrected -- in 1864 , a bootlace worm ( Lineus longissimus ) was found washed up on a Scottish shore that was 55 m ( 180 ft ) long . ( That
claim has its critics : because bootlace worms can easily stretch to several times their natural length , it is possible the worm did not actually grow to be
that length . ) Gallery ( edit ) A lion 's mane jelly capturing a sea gooseberry Lion 's mane jellyfish with full threads visible Lion 's mane jellyfish
contracted Lion 's mane jellyfish in star formation Lion 's mane jellyfish open , showing underside Life - sized model in the Smithsonian Museum of Natural
History , Washington DC , US Small , dead lion 's mane jelly washing up on the beach Blue lion 's mane jellyfish in Askeröfjorden outside Stenungsund , Sweden .
References ( edit ) Jump up ^ Hair Jelly ( Cyanea capillata ) . Australian Venom Research Unit . ^ Jump up to : `` Lion 's Mane Jellyfish -- Reference Library
'' . redOrbit . Retrieved 2010 - 09 - 03 .
</item 8>

<item 9>
Lion's mane jellyfish
This unusual length -- longer than a blue whale -- has earned it the status of one of the longest known animals in the world . Ecology ( edit ) As coldwater
species , these jellyfish can not cope with warmer waters . The jellyfish are pelagic for most of their lives but tend to settle in shallow , sheltered bays
towards the end of their one - year lifespan . In the open ocean , lion 's mane jellyfish act as floating oases for certain species , such as shrimp ,
medusafish , butterfish , harvestfish , and juvenile prowfish , providing both a reliable source of food and protection from predators . Predators of the lion
's mane jellyfish include seabirds , larger fish such as ocean sunfish , other jellyfish species , and sea turtles . The leatherback sea turtle feeds almost
exclusively on them in large quantities during the summer season around Eastern Canada . The jellyfish themselves feed mostly on zooplankton , small fish ,
ctenophores , and moon jellies .
</item 9>

<item 10>
After metamorphosis, crown-of-thorns starfish shift from bilateral larvae to five-armed juveniles 0.4–1 mm across, with a body axis unrelated to the larva’s.
They feed by extending their stomach over coralline algae on concealed surfaces, leaving white scars on the algae’s pink-to-red tissue. Over the next 5–7
months, they grow and add arms and madreporites until reaching the adult number.
</item 10>

<item 11>
The cited research covers crown-of-thorns starfish taxonomy and origins, management impacts on coral reefs, and reproductive, larval, feeding, and nutritional
biology. Jones (1976) reported a laboratory-reared hybrid (*Acanthaster planci* × *A. brevispinus*) reaching maturity; later studies examined the species’
affinities and larval development.
</item 11>

<item 12>
Lion's mane jellyfish
Lion 's mane jellyfish - wikipedia Lion 's mane jellyfish Jump to : navigation , search Lion 's mane jellyfish Scientific classification Kingdom : Animalia
Phylum : Cnidaria Class : Scyphozoa Order : Semaeostomeae Family : Cyaneidae Genus : Cyanea Species : C. capillata Binomial name Cyanea capillata ( Linnaeus ,
1758 ) The lion 's mane jellyfish ( Cyanea capillata ) , also known as the giant jellyfish or the hair jelly , is the largest known species of jellyfish . Its
range is confined to cold , boreal waters of the Arctic , northern Atlantic , and northern Pacific Oceans . It is common in the English Channel , Irish Sea ,
North Sea and in western Scandinavian waters south to Kattegat and Øresund . It may also drift in to the south - western part of the Baltic Sea ( where it can
not breed due to the low salinity ) . Similar jellyfish -- which may be the same species -- are known to inhabit seas near Australia and New Zealand .
</item 12>

<item 13>
Lion's mane jellyfish
Jellyfishfacts.net . Retrieved 2010 - 09 - 03 . ^ Jump up to : http://mentalfloss.com/article/61609/15-facts-about-lions-mane-jellyfish Jump up ^
https://www.mayoclinic.org/diseases-conditions/jellyfish-stings/symptoms-causes/syc-20353284 Jump up ^
https://www.siliconrepublic.com/innovation/jellyfish-sting-vinegar-lions-mane Jump up ^ `` 150 Stung By Jellyfish At Rye Beach -- New Hampshire News Story --
WMUR Manchester '' . Wmur.com. 2010 - 07 - 21 . Archived from the original on 2011 - 10 - 14 . Retrieved 2010 - 09 - 03 . Jump up ^
http://www.hoaxorfact.com/pranks/picture-of-giant-lion-s-mane-jellyfish-facts.html Jump up ^ Carwardine , M. 1995 . The Guinness Book of Animal Records .
Guinness Publishing . p. 232 .
</item 13>

<item 14>
Lion's mane jellyfish
Normally there is no real danger to humans ( with exception of people suffering from special allergy ) . But in cases when someone has been stung over large
parts of his / her body , and not just by the longest tentacles , but by the whole jellyfish ( including the inner tentacles , of which there are around 1200 )
, a visit to a health care centre or similar is recommendable . Although rare , at deep water severe stings can also cause panic followed by drowning . To
confuse a Lion 's Mane sting with other Bell jellyfish is perhaps not of larger importance ( although this field is poorly investigated ) , but to assume a
sting from a Portuguese man o ' war and usually even worse , from any Box jellyfish especially like the Sea Wasp , to be a Lion 's Mane , can be lethal . Though
any contact with the latter one is so extremely painful and very deadly that it immediately becomes obvious . On a July day in 2010 , around 150 beachgoers were
stung by the remains of a lion 's mane jellyfish that had broken up into countless pieces in Wallis Sands State Beach , Rye , New Hampshire , in the United
States .
</item 14>

<item 15>
Lion's mane jellyfish
By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit
organization . About Wikipedia
</item 15>

<item 16>
The lion’s mane jellyfish (Cyanea capillata), found mainly in cold Arctic and northern Atlantic and Pacific waters, is the largest known jellyfish. A record
specimen had a 2.3 m bell and 37 m tentacles. It eats zooplankton, small fish and other jellyfish, while serving as shelter for some marine animals; predators
include leatherback turtles. Its roughly year-long life cycle includes larval, polyp, ephyra and medusa stages
</item 16>

<item 17>
Lion's mane jellyfish
Considering the size of the species , it is possible that this mass incident was caused by a single specimen . In popular culture ( edit ) The lion 's mane
jellyfish appears in the Sherlock Holmes short story `` The Adventure of the Lion 's Mane '' published in The Case - Book of Sherlock Holmes . Holmes discovers
at the end of the story that the true killer of a professor who died shortly after going swimming ( shouting `` the lion 's mane '' before he succumbed ) was
actually this jellyfish . Suspicion was originally laid upon the professor 's rival in love , until the latter was similarly attacked ( he survived , although
badly stung ) . In the context of the story , it is only because the school professor has a weak heart that he succumbs , as is confirmed by the survival of the
second victim . A photograph widely distributed on the internet appears to show an anomalously large lion 's mane dwarfing a nearby diver by several times . The
photo was subsequently shown to be a hoax . On the popular television program QI the show claimed that the longest animal in the world was the lion 's mane
jellyfish .
</item 17>

<item 18>
Lion's mane jellyfish
wikipedia.org/w/index.php?title=Lion%27s_mane_jellyfish&oldid=834313563 '' Categories : Semaeostomeae Animals described in 1758 Hidden categories : Articles
with ' species ' microformats All articles with unsourced statements Articles with unsourced statements from February 2012 Talk Contents About Wikipedia
Wikispecies Azərbaycanca Català Cebuano Čeština Dansk Deutsch Español Esperanto فارسی Français Frysk Gaeilge 한국어 Bahasa Indonesia Íslenska Italiano עברית
Lietuvių Magyar Nederlands Norsk Norsk nynorsk پنجابی Polski Português Română Русский Simple English Suomi Svenska Türkçe Tiếng Việt Winaray 中文 26 more Edit
links This page was last edited on 5 April 2018 , at 01 : 30 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms
may apply . By using this site , you agree to the Terms of Use and Privacy Policy .
</item 18>

<item 19>
Lion's mane jellyfish
Size seems to dictate coloration : larger specimens are a vivid crimson to dark purple while smaller specimens grade to a lighter orange or tan , occasionally
colorless . The bell of the lion 's mane jellyfish is scalloped into eight lobes ( lappets ) , each lobe containing from 70 to 150 tentacles , arranged in four
fairly distinct rows . Along the bell margin is a balance organ at each of the eight indentations between the lobes -- the rhopalium -- which helps the
jellyfish orient itself . From the central mouth extend broad frilly oral arms with many stinging cells . Closer to its mouth , its total number of tentacles
are around 1200 . The long , thin tentacles which emanate from the bell 's subumbrella have been characterised as `` extremely sticky '' ; they also have
stinging cells . The tentacles of larger specimens may trail as long as 30 m ( 100 ft ) or more , with the tentacles of the longest known specimen measured at
37 m ( 120 ft ) in length .
</item 19>

<item 20>
Lion's mane jellyfish
The Guinness Book of Animal Records . Guinness Publishing . p. 232 . Other sources ( edit ) British Marine Life Study Society -- C. capillata and C. lamarcki
Marine Life Information ( UK ) Marine Biological Laboratory ( Massachusetts ) Pacific Coast jellies External links ( edit ) Wikimedia Commons has media related
to Cyanea capillata . Taxon identifiers Wd : Q522939 ADW : Cyanea_capillata ARKive : cyanea - capillata BioLib : 126478 EoL : 1005690 EPPO : CYNECA Fauna
Europaea : 240643 GBIF : 2264478 iNaturalist : 69838 ITIS : 51671 NCBI : 27804 WoRMS : 135301 Retrieved from `` https://en.wikipedia.org/w/index.
</item 20>
=== END ITEM id=0dd80864df5cd8ef ===

=== ITEM id=656041704e773c4e ===
Gold sentences and facts:
Sentence 0: It was confirmed on 25 January 2018 , that Dancing on Ice had been recommissioned for an eleventh series to air in 2019 .
  Fact 0.0: On 25 January 2018, it was confirmed that Dancing on Ice had been recommissioned.
  Fact 0.1: Dancing on Ice was recommissioned for an eleventh series.
  Fact 0.2: The eleventh series is to air in 2019.

Retrieved items:
<item 1>
Dancing on Ice
23 27 March 2011 9.35 2011 8.15 7 23 8 January 2012 8.42 25 March 2012 7.01 2012 6.63 8 19 6 January 2013 7.49 10 March 2013 7.36 2013 6.32 9 19 5 January 2014
6.76 9 March 2014 5.98 2014 5.04 10 10 7 January 2018 8.56 11 March 2018 2018 Awards Year Group Award Result Reference ( s ) 2006 National Television Awards
Most Popular Entertainment Programme Nominated 2007 National Television Awards Most Popular Talent Show Nominated 2008 National Television Awards Most Popular
Talent Show Nominated TV Quick Awards Best Talent Show Nominated 2009 National Television Awards Most Popular Talent Show Nominated TV Quick Awards Best Talent
Show Nominated RTS Craft & Design Award Best Costume Design Won RTS Craft & Design Award Best Multicamera Work Nominated RTS Craft & Design Award Best Costume
Design Nominated 2011 National Television Awards Most Popular Talent Show Nominated RTS
</item 1>

<item 2>
Dancing on Ice
The show consists of celebrities and their professional partners figure skate in front of a panel of judges . The series , broadcast on ITV , started on 14
January 2006 and ended on 9 March 2014 after the show 's contract was not renewed by ITV . On 4 September 2017 , it was announced that a revived series would
air on ITV from 7 January 2018 with Schofield and Willoughby returning as hosts alongside a new backstage host , Jordan Banjo . It was confirmed on 25 January
2018 , that Dancing on Ice had been recommissioned for an eleventh series to air in 2019 . Contents ( hide ) 1 Background and history 1.1 Cancellation and
revival 2 Format 3 Series overview 4 Presenters , judges and coaches 5 Professionals 6 Required elements 7 Main series results 7.1 Series 1 ( 2006 ) 7.2 Series
2 ( 2007 ) 7.3 Series 3 ( 2008 ) 7.4 Series 4 ( 2009 ) 7.5 Series 5 ( 2010 ) 7.
</item 2>

<item 3>
Dancing on Ice
5 , 8.5 , 9.0 = 26.0 Eliminated Tessa Sanderson CBE Javelin Gold ( LA 1984 ) Yannick Bonheur 7.5 , 7.5 , 8.0 = 23.0 Eliminated The judges scores were added to
the studio audiences votes to decide the winner . No public vote took place , as the programme was recorded earlier in the year . Dancing on Ice Friday ( 2010 )
A brand new spin - off show for the 2010 series of Dancing on Ice , appropriately called Dancing on Ice Friday , gave viewers the insight to the training of the
celebrities over the last week . It was presented by television presenter Ben Shephard and former contestant and Loose Women star Coleen Nolan . The show was
broadcast from 8 pm to 8.30 pm on Friday evenings on ITV throughout the duration of the main shows season . STV who broadcast the main show did not broadcast
this on the Friday evening but after repeating the previous week 's main show on the following Saturday afternoon . Due to poor ratings , Dancing on Ice Friday
was axed prior to the 2011 series .
</item 3>

<item 4>
Dancing on Ice
of series 10 No. of episodes 138 Production Executive producer ( s ) Jane Beacon Katie Rawcliffe Location ( s ) Elstree Studios ( 2006 -- 10 , 2012 -- 14 )
Shepperton Studios ( 2011 ) RAF Bovingdon ( 2018 -- ) Running time 60 -- 120 minutes Production company ( s ) ITV Studios Release Original network ITV Picture
format 16 : 9 1080i ( HDTV ) 16 : 9 576i ( SDTV ) Original release Original Series : 14 January 2006 ( 2006 - 01 - 14 ) -- 9 March 2014 ( 2014 - 03 - 09 )
Revived Series : 7 January 2018 ( 2018 - 01 - 07 ) -- present External links Website Dancing on Ice is a British television show presented by Phillip Schofield
alongside Holly Willoughby from 2006 to 2011 , and Christine Bleakley from 2012 to 2014 . The show consists of celebrities and their professional partners
figure skate in front of a panel of judges .
</item 4>

<item 5>
Dancing on Ice
As part of ITV 's new revamped schedule at the start of 2008 , from the third series , the show aired on a Sunday night and featured updated music and new
titles as well as redesigned graphics . The series 3 finale was a massive draw , pulling an average 11.7 million viewers ( up from 9.6 million the previous year
) peaking at 12.6 million viewers over the two - hour slot , up over a million from series 2 . The seventh series began on 8 January 2012 , with Torvill and
Dean as coaches for which they will be paid £ 250,000 each series . Christine Bleakley was announced as the new co-presenter of the show replacing Holly
Willoughby , whilst Katarina Witt and Louie Spence replaced Emma Bunton and Jason Gardiner on the judging panel . On 20 November 2012 , it was announced that
Gardiner was to return to the panel for the 2013 series , replacing Spence .
</item 5>

<item 6>
Dancing on Ice
Dancing on Ice at itv.com Dancing on Ice at stv.tv Dancing on Ice on Facebook Dancing on Ice on Twitter Dancing on Ice on IMDb Dancing on Ice Series 5 6 7 8 9
10 Winners Celebrities Gaynor Faye Kyran Bracken Suzanne Shaw Ray Quinn Hayley Tamaddon Sam Attwater Matthew Wolfenden Beth Tweddle Jake Quickenden
Professionals Daniel Whiston Melanie Lambert Matt Evers Maria Filippov Brianne Delcourt Nina Ulanova Vanessa Bauer Other Professionals Viktoria Borzenkova
Brooke Castile Hamish Gaman Isabelle Gauthier Mark Hanretty Jodeyne Higgins Florentine Houdinière Marika Humphreys Sylvain Longchambon Pamela O'Connor Colin
Ratushniak Sean Rice Łukasz Różycki Todd Sand Olga Sharutenko Michael Zenezini Dancing on Ice around the world Versions United Kingdom United States Poland
Greece Australia Retrieved from `` https://en.wikipedia.org/w/index.
</item 6>

<item 7>
Dancing on Ice
Dancing on Ice - wikipedia Dancing on Ice Jump to : navigation , search This article is about the British series . For elsewhere , see Dancing on Ice around the
world . For the most recent series , see Dancing on Ice ( series 10 ) . Dancing on Ice Title -- card used for the 2018 revival Created by ITV Studios Creative
director ( s ) Christopher Dean ( 2006 -- 2014 ) Jayne Torvill ( 2006 -- 2014 ) Presented by Phillip Schofield Holly Willoughby Christine Bleakley Jordan Banjo
( backstage ) Judges Robin Cousins Karen Barber Jason Gardiner Karen Kresge Nicky Slater Natalia Bestemianova Ruthie Henshall Emma Bunton Louie Spence Katarina
Witt Ashley Roberts Christopher Dean Jayne Torvill Ashley Banjo Voices of Tony Gubba ( 2006 -- 13 ) Simon Reed ( 2013 -- 14 ) Matt Chapman ( 2018 ) Sam
Matterface ( 2018 -- ) Theme music composer Paul Farrer Country of origin United Kingdom Original language ( s ) English No. of series 10 No.
</item 7>

<item 8>
Dancing on Ice
The third series began on 13 January 2008 , moving to Sunday nights in the process and ended on 16 March 2008 , when Suzanne Shaw was crowned as the winner .
Schofield and Holly Willoughby returned to co-present , while Nicky Slater , Jason Gardiner and Robin Cousins returned to The Ice Panel . The third series saw
the replacement of judge Natalia Bestemianova by West End star Ruthie Henshall . And for the first time in the history of the series , a contestant withdrew due
to injury , and it was TV presenter Michael Underwood who did so .
</item 8>

<item 9>
Dancing on Ice
the show was renamed following the failure of ITV 's celebrity oriented 2005 summer schedule . Dancing on Ice is frequently compared to the BBC 's Strictly Come
Dancing . In 2004 , the BBC aired a Strictly special entitled Strictly Ice Dancing at Christmas , which was won by England goalkeeper David Seaman ( who was a
contestant in series 1 of Dancing on Ice ) . ITV 's show was given a January premiere amidst network doubts about its viability but became a surprise hit in
Britain , where it became the third highest rated television show of 2006 . It attained an impressive 13 million viewers for the final in March . Britain 's
best - known ice - skating duo and former Olympic champions Jayne Torvill and Christopher Dean help to train the aspiring dancers , and also appear throughout
the show with comments and advice . Head Coach Karen Barber also trains the skaters for the live show . From the beginning , Torvill and Dean opened every
episode with a performance , with the exception of the second , third and fourth shows of the fourth series , when Torvill performed alone due to Dean 's
recovery from a shoulder operation .
</item 9>

<item 10>
Dancing on Ice
N / A Todd Sand Kelly Holmes N / A Alexandra Schauman N / A Dr. Hilary Jones Dominic Cork Sam Nixon N / A Todd Carty N / A Tamara Sharp Andi Peters N / A Olga
Sharutenko John Barrowman N / A Keith Chegwin N / A Matej Silecky N / A Brooke Vincent Jenna Smith N / A Luke Campbell N / A Katie Stainsby N / A Vanilla Ice N
/ A Gary Lucy N / A Nina Ulanova N / A Steven Arnold Matthew Wolfenden N / A Kyran Bracken N / A Doug Webster Andrea McLean N / A Daniel Whiston Gaynor Faye
Emily Symons Linda Lusardi Roxanne Pallett Hayley Tamaddon Kerry Katona Jennifer Ellison Beth Tweddle Hayley Tamaddon Cheryl Baker Stuart Widdall N / A Coleen
Nolan Tana Ramsay N / A Michael Zenezini N / A Chloe Madeley N / A Lauren Goodger N / A Required elements From Series 1 to 8 , there was an element that the
skaters were required to perform as part of their routines .
</item 10>
=== END ITEM id=656041704e773c4e ===
