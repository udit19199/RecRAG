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

=== ITEM id=ef4fd78e51c4562f ===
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
Thanksgiving dinner
Contents ( hide ) 1 Historical menus 2 Turkey 3 Alternatives to turkey 4 Side dishes 5 Beverages 6 See also 7 References Historical menus ( edit ) 1943
Thanksgiving Day dinner menu from USS Wake Island ( CVE - 65 ) According to what traditionally is known as `` The First Thanksgiving , '' the 1621 feast between
the Pilgrims and the Wampanoag at Plymouth Colony contained waterfowl , venison , ham , lobster , clams , berries , fruit , pumpkin , and squash . William
Bradford noted that , `` besides waterfowl , there was great store of wild turkeys , of which they took many . '' Many of the foods that were included in the
first feast ( except , notably , the seafood ) have since gone on to become staples of the modern Thanksgiving dinner . Early feasts of the Order of Good Cheer
, a French Canadian predecessor to the modern Thanksgiving , featured a potluck dinner with freshly - hunted fowl , game , and fish , hunted and shared by both
French Canadians and local natives . The use of the turkey in the US for Thanksgiving precedes Lincoln 's nationalization of the holiday in 1863 .
</item 1>

<item 2>
Thanksgiving dinner
Copious leftovers are also common following the meal properly . Traditional Thanksgiving foods are sometimes specific to the day of riced potatoes , and
although some of the foods might be seen at any semi-formal meal in the United States , the meal often has something of a ritual or traditional quality . Many
Americans would say it is `` incomplete '' without cranberry sauce , stuffing or dressing , mashed potatoes and gravy , and brussels sprouts . Other commonly
served dishes include winter squash and sweet potatoes , the latter often prepared with sweeteners such as brown sugar , molasses , or marshmallows . Fresh ,
canned , or frozen corn is popular and green beans are frequently served ; in particular , green bean casserole , a product invented in 1955 by the Campbell
Soup Company to promote use of its cream of mushroom soup , has become a Thanksgiving standard . A fresh salad may be included , especially on the West Coast .
Bread rolls or biscuits and cornbread , especially in the South and parts of New England , are served . For dessert , various pies are usually served ,
particularly pumpkin pie , though apple pie , mincemeat pie , sweet potato pie , and pecan pie are often served as well .
</item 2>

<item 3>
Thanksgiving dinner
Massachusetts Plymouth Rock Native Americans Samoset Squanto Wampanoag Cornucopia National Thanksgiving Proclamation Franksgiving National Thanksgiving Turkey
Presentation William Penn Sarah Josepha Hale Blackout Wednesday Abraham Lincoln Mourt 's Relation Cuisine Thanksgiving dinner Turkey Deep - fried Tofurkey
Stuffing Gravy Butternut squash Apple cider Hazelnuts Cranberry sauce Carrots Mashed potatoes Sweet potatoes Acorn squash Yams Corn Green bean casserole Apple
pie Pumpkin pie Pecan pie Sweet potato pie Tamale Songs `` Alice 's Restaurant '' `` Bless This House '' `` Bringing In the Sheaves '' `` Come , Ye Thankful
People , Come '' `` For the Beauty of the Earth '' `` Jingle Bells '' `` Let All Things Now Living '' `` Now Thank We All Our God '' `` Over the River and
Through the Wood '' `` Simple Gifts '' `` The Thanksgiving Song '' `` We Gather Together '' `` We Plough the Fields and Scatter '' Associated events Cultural
Christmas and holiday season Harvest festivals Thanksgiving in film Thanksgiving television specials Winter festivals Lighting of the Macy 's Great Tree World
's Largest Disco Black Friday Parades Novant Health ( Charlotte ) McDonald 's ( Chicago ) America 's ( Detroit ) Oktoberfest ( Kitchener - Waterloo
</item 3>

<item 4>
Thanksgiving dinner
New York Magazine . Retrieved 2010 - 11 - 24 . Jump up ^ Wang , Frances Kai - Hwa ( November 22 , 2009 ) . `` Creating our own multicultural Thanksgiving
traditions '' . AnnArbor.com . Retrieved 2010 - 11 - 24 . Jump up ^ Bo ( November 19 , 2007 ) . `` The Day the Lees discovered Thanksgiving '' . 8Asians.com .
Retrieved 2010 - 11 - 24 . Jump up ^ Scee , Timothy ( October 4 , 2013 ) . Hanukkah Falls on Thanksgiving for the First Time Since 19th Century . Newzjunky.com
. Retrieved October 6 , 2013 . Thanksgiving History and traditions Canada Samuel de Champlain Martin Frobisher Halifax First Nations United States Pilgrims
Mayflower Plymouth Colony Plymouth ,
</item 4>

<item 5>
Thanksgiving dinner
The New York Times . Retrieved November 17 , 2017 . Jump up ^ Briggs , Mike ( July 17 , 2006 ) . `` Regional Farm Bill field hearing : Cape Girardeau , MO '' .
U.S. Senate Committee on Agriculture , Nutrition & Forestry . Jump up ^ Hart , Jay ( 2012 - 11 - 21 ) . `` Boom ! Catching up with John Madden to talk all
things ... turducken Shutdown Corner -- Yahoo Sports Canada '' . Ca.sports.yahoo.com . Retrieved 2014 - 02 - 13 . Jump up ^ D'Oro , Rachel ( November 17 , 2006
) . `` Alaskan Thanksgiving Feast : Whale Meat '' . Associated Press . Archived from the original on January 28 , 2018 . Retrieved January 28 , 2018 . Jump up ^
Duffy , Gillian ( November 4 , 2007 ) . `` The Globalist 's Thanksgiving '' . New York Magazine . Retrieved 2010 - 11 - 24 .
</item 5>

<item 6>
Mayflower
`` Simple Gifts '' `` The Thanksgiving Song '' `` We Gather Together '' `` We Plough the Fields and Scatter '' Associated events Cultural Christmas and holiday
season Harvest festivals Thanksgiving in film Thanksgiving television specials Winter festivals Lighting of the Macy 's Great Tree World 's Largest Disco Black
Friday Parades Novant Health ( Charlotte ) McDonald 's ( Chicago ) America 's ( Detroit ) Oktoberfest ( Kitchener - Waterloo ) Hollywood Christmas ( Los Angeles
) Macy 's ( New York City ) 6abc - Dunkin ' Donuts ( Philadelphia ) Celebrate the Season ( Pittsburgh ) America 's Hometown ( Plymouth ) Protests National Day
of Mourning Unthanksgiving Day Buy Nothing Day Sports Football NFL on Thanksgiving Day CFL Thanksgiving Classic English -- Latin rivalry Missouri Turkey Day
Game Turkey Day Classic Basketball AdvoCare Invitational Battle 4 Atlantis Wooden Legacy Maui Invitational Tournament Turkey Trots Atlanta Marathon Berwick Run
for the Diamonds Buffalo Turkey Trot Dallas Turkey Trot Feaster Five Road Race Manchester Road Race Others National Dog Show Pumpkin chucking Turkey bowling
Turkey Night Grand Prix Retrieved from `` https://en.wikipedia.org/w/index.
</item 6>

<item 7>
Thanksgiving dinner
There are also regional differences as to the stuffing or dressing traditionally served with the turkey . The traditional version has bread cubes , sage , onion
and celery . Southerners generally make their dressing from cornbread , while those in other parts of the country make stuffing from white , wheat or rye bread
as the base . One or several of the following may be added to the dressing / stuffing : oysters , apples , chestnuts , raisins , and sausages or the turkey 's
giblets . Other dishes reflect the region or cultural background of those who have come together for the meal . For example , Sauerkraut ( among those in the
Mid-Atlantic ; especially Baltimore ) is sometimes served . Many African Americans and Southerners serve baked macaroni and cheese and collard greens , along
with chitterlings and sweet potato pie , while some Italian - Americans often have lasagne on the table and Ashkenazi Jews may serve noodle kugel , a sweet
dessert pudding . Other Jewish families may consume foods commonly associated with Hanukkah , such as latkes or a sufganiyah ; the two holidays are usually in
close proximity and on extremely rare occasions overlap .
</item 7>

<item 8>
Thanksgiving dinner
Ham is often served alongside turkey in many non-traditional households . Goose and duck , foods which were traditional European centerpieces of Christmas
dinners before being displaced , are now sometimes served in place of the Thanksgiving turkey . Sometimes , fowl native to the region where the meal is taking
place is used ; for example , an article in Texas Monthly magazine suggested quail as the main dish for a Texan Thanksgiving feast . John Madden , who appeared
on television for the NFL Thanksgiving Day game from 1981 to 2001 , frequently advocated his fondness for the turducken , deboned turkey , duck and chicken
nested inside each other then cooked . In a few areas of the West Coast of the United States , Dungeness crab is common as an alternate main dish , as crab
season starts in early November . Similarly , Thanksgiving falls within deer hunting season in the Northeastern United States , which encourages the use of
venison as a centerpiece . Vegetarians or vegans may have a tofu , wheat gluten or lentil - based substitute ; or stuffed squash . In Alaskan villages , whale
meat is sometimes eaten.
</item 8>

<item 9>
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
</item 9>

<item 10>
Thanksgiving dinner
It is not unheard of for Mexican Americans to serve their turkey with mole and roasted corn . In Puerto Rico , the Thanksgiving meal is completed with arroz con
gandules ( rice with pigeon peas ) or arroz con maiz ( rice with corn ) , pasteles ( root tamales ) stuffed with turkey , pumpkin - coconut crème caramel , corn
bread with longaniza , potato salad , roasted white sweet potatoes and Spanish sparkling hard cider . Turkey in Puerto Rico is stuffed with mofongo . Cuban -
Americans traditionally serve the turkey alongside a small roasted pork and include white rice and black beans or kidney beans . Vegetarians or vegans have been
known to serve alternative entree centerpieces such as a large vegetable pie or a stuffed and baked pumpkin or tofu substitutes . Many Midwesterners ( such as
Minnesotans ) of Norwegian or Scandinavian descent set the table with lefse . Beverages ( edit ) The beverages at Thanksgiving can vary as much as the side
dishes , often depending on who is present at the table and their tastes . Spirits or cocktails sometimes may be served before the main meal .
</item 10>

<item 11>
Thanksgiving dinner
F.L. Gillette , et al. , had the following menu : oysters on half shell , cream of chicken soup , fried smelts , sauce tartare , roast turkey , cranberry sauce
, mashed potatoes , baked squash , boiled onions , parsnip fritters , olives , chicken salad , venison pastry , pumpkin pie , mince pie , Charlotte russe ,
almond ice cream , lemon jelly , hickory nut cake , cheese , fruits and coffee . Sugar , among other food commodities , was rationed from 1942 to 1946 . In 1947
, as part of a voluntary rationing campaign , the Harry Truman Administration attempted to promote `` Poultryless Thursdays , '' discouraging Americans from
eating poultry or egg products on Thursdays . Because Thanksgiving is always on a Thursday , this meant that turkey and pumpkin pie , two Thanksgiving staples ,
were forbidden , not only for that holiday , but for Christmas and New Year 's Day as well , since those holidays landed on Thursday in 1947 . ( Pumpkin pie was
forbidden because it contained eggs . )
</item 11>

<item 12>
Thanksgiving dinner
Spirits or cocktails sometimes may be served before the main meal . On the dinner table , unfermented apple cider ( still or sparkling ) or wine are often
served . Pitchers of sweet tea can often be found on Southern tables . Beaujolais nouveau is sometimes served , and the beverage has been marketed as a
Thanksgiving drink since the producers of the wine ( which is made available only for a short window each year ) set the annual release date to be one week
before Thanksgiving beginning in 1985 . See also ( edit ) List of dining events References ( edit ) Wikimedia Commons has media related to Thanksgiving dinner .
Jump up ^ History.com Staff ( 2009 ) , `` History of Thanksgiving '' , History , A + E Networks , archived from the original on January 21 , 2018 , retrieved
November 12 , 2017 Jump up ^ Sifton , Sam ( November 15 , 2016 ) , `` The American Thanksgiving '' , New York Times , retrieved November 12 , 2017 Jump up ^
Dickson , James G. ( 1992 ) . The Wild Turkey : Biology and Management . National Wild Turkey Federation .
</item 12>

<item 13>
Thanksgiving dinner
Thanksgiving dinner - wikipedia Thanksgiving dinner Jump to : navigation , search ( Almost Traditional ) Thanksgiving Dinner The centerpiece of contemporary
Thanksgiving in the United States and Canada is a large meal , generally centered on a large roasted turkey . It is served with a variety of side dishes which
vary from traditional dishes such as mashed potatoes , stuffing , and cranberry sauce , to ones that reflect regional or cultural heritage . The majority of the
dishes in the traditional American version of Thanksgiving dinner are made from foods native to the New World , as according to tradition the Pilgrims received
these foods , or learned how to grow them , from the Native Americans . Thanksgiving dinner is the largest eating event in the United States ; people eat more
on Thanksgiving than on any other day of the year .
</item 13>

<item 14>
Thanksgiving dinner
Most Thanksgiving turkeys are stuffed with a bread - based mixture and roasted . Sage is the traditional herb added to the stuffing , along with chopped celery
, carrots , and onions . Other ingredients , such as chopped chestnuts or other tree nuts , crumbled sausage or bacon , cranberries , raisins , or apples , may
be added to stuffing . If this mixture is prepared outside the bird , it may be known as dressing . Deep - fried turkey is rising in popularity due to its
shorter preparation time , but carries safety risks . The consumption of turkey on Thanksgiving is so ingrained in American culture that each year since 1947 ,
the National Turkey Federation has presented a live turkey to the President of the United States prior to each Thanksgiving . These turkeys were initially
slaughtered and eaten for the President 's Thanksgiving dinner ; since 1989 , the presented turkeys have typically been given a mock pardon to great fanfare and
sent to a park to live out the rest of their usually short natural lives . Alternatives to turkey ( edit ) Non-traditional foods other than turkey are sometimes
served as the main dish for a Thanksgiving dinner . Ham is often served alongside turkey in many non-traditional households .
</item 14>

<item 15>
Thanksgiving dinner, the United States’ biggest annual eating occasion, usually centers on roasted turkey with stuffing, potatoes, gravy, cranberry sauce,
vegetables, and pies. The 1621 Pilgrim-Wampanoag feast included game, seafood, fruit, pumpkin, and squash; turkey became common later. Regional and cultural
variations include ham, seafood, venison, tamales, macaroni and cheese, and vegetarian dishes. In 1947, Truman’s proposed “Poultry
</item 15>

<item 16>
Thanksgiving dinner
McDonald 's ( Chicago ) America 's ( Detroit ) Oktoberfest ( Kitchener - Waterloo ) Hollywood Christmas ( Los Angeles ) Macy 's ( New York City ) 6abc - Dunkin
' Donuts ( Philadelphia ) Celebrate the Season ( Pittsburgh ) America 's Hometown ( Plymouth ) Protests National Day of Mourning Unthanksgiving Day Buy Nothing
Day Sports Football NFL on Thanksgiving Day CFL Thanksgiving Classic English -- Latin rivalry Missouri Turkey Day Game Turkey Day Classic Basketball AdvoCare
Invitational Battle 4 Atlantis Wooden Legacy Maui Invitational Tournament Turkey Trots Atlanta Marathon Berwick Run for the Diamonds Buffalo Turkey Trot Dallas
Turkey Trot Feaster Five Road Race Manchester Road Race Others National Dog Show Pumpkin chucking Turkey bowling Turkey Night Grand Prix Cuisine of the United
States Historical Cuisine of the Thirteen Colonies Thanksgiving dinner Regional List of regional dishes of the United States Allentown , Pennsylvania Appalachia
California Cincinnati Kentucky Hawaii Mid-Atlantic Midwestern Chicago New England New Jersey New Mexico New Orleans New York City Omaha Pacific Northwest
Philadelphia Puerto Rico Southern St.
</item 16>

<item 17>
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
</item 17>

<item 18>
Thanksgiving dinner
( Pumpkin pie was forbidden because it contained eggs . ) The National Poultry and Egg Board furiously lobbied the President to cease promoting the plan ; it
culminated in a truce at the National Thanksgiving Turkey Presentation shortly before Thanksgiving . Turkey was no longer forbidden , but Eggless Thursdays
remained for the rest of the year , meaning no pumpkin pie was served at the White House dinner that year . Turkey ( edit ) Oven roasted turkey Turkey is the
most common main dish of a Thanksgiving dinner , to the point where Thanksgiving is sometimes colloquially called `` Turkey Day . '' In 2006 , American turkey
growers were expected to raise 270 million turkeys , to be processed into five billion pounds of turkey meat valued at almost $8 billion , with one third of all
turkey consumption occurring in the Thanksgiving - Christmas season , and a per capita consumption of almost 18 pounds ( 8.2 kg ) . The Broad Breasted White
turkey is particularly bred for Thanksgiving dinner and similar large feasts ; its large size ( specimens can grow to over 40 pounds ) and meat content make it
ideal for such situations , although the breed must be artificially bred and suffers from health problems due to its size .
</item 18>

<item 19>
Thanksgiving dinner
Alexander Hamilton proclaimed that no `` Citizen of the United States should refrain from turkey on Thanksgiving Day , '' and Benjamin Franklin had high regard
for the wild turkey as an American icon , but turkey was uncommon as Thanksgiving fare until after 1800 . By 1857 , turkey had become part of the traditional
dinner in New England . A Thanksgiving Day dinner served to the Civilian Conservation Corps in 1935 included : pickles , green olives , celery , roast turkey ,
oyster stew , cranberry sauce , giblet gravy , dressing , creamed asparagus tips , snowflake potatoes , baked carrots , hot rolls , fruit salad , mince meat pie
, fruit cake , candies , grapes , apples , clams , fish , and many other food harvests . French drip coffee , cigars and cigarettes . The White House Cook Book
, 1887 , by Mrs. F.L. Gillette , et al.
</item 19>

<item 20>
Thanksgiving dinner
In Alaskan villages , whale meat is sometimes eaten. Irish immigrants have been known to have prime rib of beef as their centerpiece since beef in Ireland was
once a rarity ; families would save up money for this dish to signify newfound prosperity and hope . In the United States , a globalist approach to Thanksgiving
has become common with the impact of immigration . Basic `` Thanksgiving '' ingredients , or the intent of the holiday , can be transformed to a variety of
dishes by using flavors , techniques , and traditions from their own cuisines . Others celebrate the holiday with a variety of dishes particularly when there is
a crowd to be fed , guest 's tastes vary and considering the financial means available . Side dishes ( edit ) A Thanksgiving meal in New England Green bean
casserole Many offerings are typically served alongside the main dish -- so many that , because of the amount of food , the Thanksgiving meal is sometimes
served midday or early afternoon to make time for all the eating , and preparation may begin at dawn or on days prior . Copious leftovers are also common
following the meal properly .
</item 20>
=== END ITEM id=ef4fd78e51c4562f ===

=== ITEM id=96a4c45bf1bd4f01 ===
Gold sentences and facts:
Sentence 0: After their plane crashes in the woods , Dr. Meredith Grey ( Ellen Pompeo ) , Dr. Lexie Grey ( Chyler Leigh ) , Dr. Cristina Yang ( Sandra Oh ) , Dr. Arizona Robbins ( Jessica Capshaw ) , Dr. Derek Shepherd ( Patrick Dempsey ) , and Dr. Mark Sloan ( Eric Dane ) desperately fight to stay alive . Meredith is relatively unscathed , while the rest have serious injuries : the pilot , Jerry ( James LeGros ) , has a major spine injury , and Yang dislocates her arm . Robbins ' femur is broken and sticking through the skin , Sloan has serious internal injuries ; though initially adrenaline keeps him on his feet . Shepherd is sucked out the side of the plane and awakens alone in the wood ; his mangled hand having been pushed through the door of the plane . However , none are in as bad shape as Lexie , who is crushed under a piece of the plane . While Meredith searches for Shepherd , Yang and Sloan try to move the debris off Lexie . Eventually , the two realize that they can not save her , so Sloan holds her hand while she dies , telling her that he loves her . As Sloan tells her of the life the two were meant to have together , Lexie dies with a smile on her face just as Meredith and Yang are approaching .
  Fact 0.0: After their plane crashes in the woods, six doctors desperately fight to stay alive.
  Fact 0.1: Dr. Meredith Grey is played by Ellen Pompeo.
  Fact 0.2: Dr. Lexie Grey is played by Chyler Leigh.
  Fact 0.3: Dr. Cristina Yang is played by Sandra Oh.
  Fact 0.4: Dr. Arizona Robbins is played by Jessica Capshaw.
  Fact 0.5: Dr. Derek Shepherd is played by Patrick Dempsey.
  Fact 0.6: Dr. Mark Sloan is played by Eric Dane.
  Fact 0.7: Meredith is relatively unscathed.
  Fact 0.8: The other doctors have serious injuries.
  Fact 0.9: The pilot, Jerry (played by James LeGros), has a major spine injury.
  Fact 0.10: Yang dislocates her arm.
  Fact 0.11: Robbins' femur is broken and sticking through the skin.
  Fact 0.12: Sloan has serious internal injuries.
  Fact 0.13: Initially, adrenaline keeps Sloan on his feet.
  Fact 0.14: Shepherd is sucked out the side of the plane and awakens alone in the woods.
  Fact 0.15: Shepherd's mangled hand was pushed through the door of the plane.
  Fact 0.16: No one is in as bad shape as Lexie.
  Fact 0.17: Lexie is crushed under a piece of the plane.
  Fact 0.18: While Meredith searches for Shepherd, Yang and Sloan try to move the debris off Lexie.
  Fact 0.19: Eventually, Yang and Sloan realize they cannot save Lexie.
  Fact 0.20: Sloan holds Lexie's hand while she dies.
  Fact 0.21: Sloan tells Lexie that he loves her.
  Fact 0.22: Sloan tells Lexie about the life the two were meant to have together.
  Fact 0.23: Lexie dies with a smile on her face.
  Fact 0.24: Meredith and Yang are approaching just as Lexie dies.
Sentence 1: `` Flight '' is the twenty - fourth and final episode of the eighth season of the American television medical drama Grey 's Anatomy , and the show 's 172nd episode overall . It was written by series creator Shonda Rhimes , and directed by Rob Corn . The episode was originally broadcast on the American Broadcasting Company ( ABC ) in the United States on May 17 , 2012 . In the episode , six doctors from Seattle Grace Mercy West Hospital who are victims of an aviation accident fight to stay alive , but Dr. Lexie Grey ( Chyler Leigh ) ultimately dies . Other storylines occur in Seattle where Dr. Richard Webber ( James Pickens , Jr . ) plans his annual dinner for the departing residents , Dr. Owen Hunt ( Kevin McKidd ) fires Dr. Teddy Altman ( Kim Raver ) , and Dr. Miranda Bailey ( Chandra Wilson ) gets engaged .
  Fact 1.0: 'Flight' is the twenty-fourth and final episode of the eighth season of the American television medical drama Grey's Anatomy.
  Fact 1.1: 'Flight' is the show's 172nd episode overall.
  Fact 1.2: 'Flight' was written by series creator Shonda Rhimes.
  Fact 1.3: 'Flight' was directed by Rob Corn.
  Fact 1.4: 'Flight' was originally broadcast on the American Broadcasting Company (ABC) in the United States on May 17, 2012.
  Fact 1.5: In the episode, six doctors from Seattle Grace Mercy West Hospital who are victims of an aviation accident fight to stay alive.
  Fact 1.6: In the episode, Dr. Lexie Grey (played by Chyler Leigh) ultimately dies.
  Fact 1.7: Other storylines occur in Seattle.
  Fact 1.8: Dr. Richard Webber (played by James Pickens, Jr.) plans his annual dinner for the departing residents.
  Fact 1.9: Dr. Owen Hunt (played by Kevin McKidd) fires Dr. Teddy Altman (played by Kim Raver).
  Fact 1.10: Dr. Miranda Bailey (played by Chandra Wilson) gets engaged.

Retrieved items:
<item 1>
Flight (Grey's Anatomy)
I 've done very little greenscreen work , but it 's just a pooper . I do n't care how much you blow that fan on my face , there 's not a helicopter coming at me
. It 's really hard to manufacture the clear reality of what that is , but when you are on a mountain and you are freezing , you 're freezing . '' -- Oh 's
impressions on shooting in the mountains The episode was written by Shonda Rhimes , and directed by Rob Corn . Featured music included The Paper Kites ' ``
Featherstone '' and Feist 's ' Graveyard `` . Filming took place in Big Bear Lake , California , a location previously used in the seventh season for Yang and
Shepherd 's fishing trip . Commenting on the filming conditions , Leigh said : `` It would rain and be sunny and hot . I never died before ( on camera ) . That
sounds funny saying that . I think everyone has an emotional wellspring and that happened to be a moment where I was sprung . Everybody was very accommodating
-- the crew , cast .
</item 1>

<item 2>
Flight (Grey's Anatomy)
`` ' Grey 's Anatomy ' recap : Major death in season finale ' Flight ' '' . Digital Spy . Nat Mags . Retrieved May 22 , 2012 . Jump up ^ Stransky , Tanner ( May
18 , 2012 ) . `` ' Grey 's Anatomy ' season finale recap : A Grey Goes Down '' . Entertainment Weekly . Time Inc . Retrieved May 22 , 2012 . Jump up ^ Bierly ,
Mandi ( May 29 , 2012 ) . `` Grey 's Anatomy , Chyler Leigh , ... TV Season Finale Awards : YOUR 2012 Winners ! Photo 9 of 20 '' . Entertainment Weekly . Time
Inc . Retrieved June 17 , 2012 . Jump up ^ Bierly , Mandi ( May 29 , 2012 ) . `` Grey 's Anatomy , Ellen Pompeo TV Season Finales TV Season Finale Awards : YOUR
2012 Winners ! Photo 12 of 20 '' . Entertainment Weekly . Time Inc . Retrieved June 18 , 2012 .
</item 2>

<item 3>
Flight (Grey's Anatomy)
`` Thursday Final Ratings : ' Big Bang Theory ' , ' Idol ' , ' Vampire Diaries ' , ' Office ' , ' Secret Circle ' , ' Grey 's ' Adjusted Up ; ' Touch ' , '
Scandal ' Adjusted Down '' . TV by the Numbers . Zap2it . Retrieved July 22 , 2012 . ^ Jump up to : Seidman , Robert ( May 20 , 2011 ) . `` Thursday Final
Ratings : ' American Idol , ' ' Big Bang , ' ' The Office , ' ' Grey 's , ' ' Mentalist ' Adjusted Up '' . TV by the Numbers . Zap2it . Retrieved May 21 , 2011
. Jump up ^ Lane , Tanya ( May 21 , 2012 ) . `` Grey 's Anatomy Season Finale Review : Tears and Gore Galore '' . Poptimal . Retrieved May 22 , 2012 . Jump up ^
Lee , Ben ( May 18 , 2012 ) . `` ' Grey 's Anatomy ' recap : Major death in season finale ' Flight ' '' .
</item 3>

<item 4>
Flight (Grey's Anatomy)
Lexie 's death was also nominated under the `` Best ( Presumed ) Death '' category , while the plane crash 's aftermath was nominated as the `` Best
Non-romantic Cliffhanger '' , and the episode in entirety was nominated for the special award for `` Biggest Regret That I Did n't See It , I Just Heard or Read
About It '' . Entertainment Weekly later named the scene where Meredith is crying one of the best crying scenes of 2012 . In TVLine 's review of 2012 , Lexie 's
death was runner - up for `` Biggest Tearjerker '' . The episode is nominated at the NAACP Image Awards under the Outstanding Writing in a Dramatic Series
category for Rhimes . References ( edit ) Jump up ^ Goldberg , Lesley ( June 25 , 2012 ) . `` Emmys 2012 : ' Grey 's Anatomy 's ' Sandra Oh on Cristina 's
Emotional Season '' . The Hollywood Reporter . Prometheus Global Media . Retrieved July 21 , 2012 . Jump up ^ Writer : Rhimes , Shonda .
</item 4>

<item 5>
Flight (Grey's Anatomy)
Owen Hunt ( Kevin McKidd ) , the chief of surgery , fires her to free her from the hospital where her husband died . As the episode ends , Hunt picks up his
messages to discover the surgical team never made it to Boise . The residents , finally excited to celebrate at Webber 's dinner , are left waiting for their
stranded friends . The remaining crash survivors are left struggling to stay awake as their last match goes out . In the closing monologue , Meredith repeats
the opening to the speech that Webber gave in the pilot episode of the series . Production ( edit ) `` It was so hard . It was physically and emotionally
challenging because you 're constantly at extremely high stakes . The physicality for Cristina , she had to do a lot of things with one arm , and I had to do a
lot of things with one shoe . You 're running around the mountain with one shoe and one arm basically and doing things that way . And it 's like we 've had this
cushy time on stages and in the hospital . But being out in the open on the side of a mountain was exhilarating ; you can not beat location work .
</item 5>

<item 6>
Alex Karev
Grey 's Anatomy . American Broadcasting Company . Archived from the original on March 3 , 2011 . Retrieved June 13 , 2013 . Jump up ^ Rhimes , Shonda ( May 7 ,
2006 ) . `` Shonda on `` Damage Case '' `` . Grey Matter . American Broadcasting Company . Archived from the original on May 15 , 2009 . Retrieved June 13 ,
2013 . Jump up ^ Paiz , Carolina ( November 30 , 2006 ) . `` Carolina Paiz on `` Do n't Stand So Close To Me '' `` . Grey Matter . American Broadcasting Company
. Archived from the original on July 2 , 2013 . Retrieved June 13 , 2013 . Jump up ^ `` Justin Chambers Biography '' . Yahoo . Yahoo ! Movies . Retrieved
February 27 , 2013 . Jump up ^ `` Buy Grey 's Anatomy : Season Four ( Blu - ray ) at Amazon Grey 's Anatomy : Season Four ( Blu - ray ) '' . DVD Verdict .
</item 6>

<item 7>
Flight (Grey's Anatomy)
Retrieved December 16 , 2012 . External links ( edit ) `` Flight '' at ABC.com `` Flight '' on IMDb `` Flight '' at TV.com ( hide ) Grey 's Anatomy episodes
Season 1 `` A Hard Day 's Night '' `` If Tomorrow Never Comes '' Season 2 `` Into You Like a Train '' `` It 's the End of the World '' `` As We Know It '' ``
Losing My Religion '' Season 3 `` Time Has Come Today '' `` I Am a Tree '' `` Great Expectations '' `` Wishin ' and Hopin ' '' `` Did n't We Almost Have It All
? ''
</item 7>

<item 8>
Flight (Grey's Anatomy)
Jump up ^ Writer : Rhimes , Shonda . Director : Corn , Rob ( May 17 , 2012 ) . `` Flight '' . Grey 's Anatomy . Season 8 . American Broadcasting Company . Jump
up ^ `` Season 8 , Episode : 24 `` Flight '' Music `` . TV Fanatic . SheKnows Entertainment . Retrieved July 22 , 2012 . Jump up ^ Dos Santos , Kristin ( May 1
, 2012 ) . `` Spoiler Chat Daily : American Horror Story Season Two Scoop ! Plus , Grey 's , True Blood and More ! '' . E ! Online . NBCUniversal . Retrieved
July 21 , 2012 . Jump up ^ Hilton , Perez ( June 24 , 2010 ) . `` Chyler Leigh Describes Filming Deets Behind Grey 's Anatomy Death ! '' . PerezHilton.com .
Retrieved July 21 , 2012 . Jump up ^ Goldberg , Lesley ( April 26 , 2012 ) .
</item 8>

<item 9>
Flight (Grey's Anatomy)
Grey 's Anatomy has once again managed to shock with its season finale . '' While she appreciated the `` realism and authenticity that Grey 's is known for '' ,
she found the episode was `` almost too much '' as it was `` extremely gory and difficult to watch , initially because of the grisly wounds '' but later because
of the `` heavy and emotional things that transpired '' . She thought Pompeo gave one of her best performances when her character learned that her sister was
dead . Digital Spy 's Ben Lee found Leigh 's and Dane 's performances `` phenomenal '' and added that he had probably never seen a better performance from Dane
. He described the moment the two actors shared as `` truly poignant '' . To him , Lexie 's death felt like a finale , which was thus too early . As for what
was happening in Seattle Grace , he thought it was `` a bit pointless '' and `` uninteresting '' except Altman 's departure , which he deemed `` the most
significant moment at the hospital '' . Entertainment Weekly 's Tanner Stransky commented of Lexie 's death : `` It was an intense death .
</item 9>

<item 10>
Flight (Grey's Anatomy)
Entertainment Weekly . Time Inc . Retrieved June 18 , 2012 . Jump up ^ Bierley , Mandi ( May 29 , 2012 ) . `` Grey 's Anatomy , Ellen Pompeo , ... TV Season
Finale Awards : YOUR 2012 Winners ! Photo 16 of 20 '' . Entertainment Weekly . Time Inc . Retrieved June 18 , 2012 . Jump up ^ Bierley , Mandi ( May 29 , 2012 )
. `` Best ( Presumed ) Death '' . Entertainment Weekly . Time Inc . Retrieved July 22 , 2012 . Jump up ^ Bierley , Mandi ( May 29 , 2012 ) . `` Best
Non-romantic Cliffhanger '' . Entertainment Weekly . Time Inc . Retrieved July 22 , 2012 . Jump up ^ Bierley , Mandi ( May 29 , 2012 ) . `` Biggest Regret That
I Did n't See It , I Just Heard or Read About It '' . Entertainment Weekly . Time Inc .
</item 10>

<item 11>
Flight (Grey's Anatomy)
Mark Sloan ( Eric Dane ) desperately fight to stay alive . Meredith is relatively unscathed , while the rest have serious injuries : the pilot , Jerry ( James
LeGros ) , has a major spine injury , and Yang dislocates her arm . Robbins ' femur is broken and sticking through the skin , Sloan has serious internal
injuries ; though initially adrenaline keeps him on his feet . Shepherd is sucked out the side of the plane and awakens alone in the wood ; his mangled hand
having been pushed through the door of the plane . However , none are in as bad shape as Lexie , who is crushed under a piece of the plane . While Meredith
searches for Shepherd , Yang and Sloan try to move the debris off Lexie . Eventually , the two realize that they can not save her , so Sloan holds her hand
while she dies , telling her that he loves her . As Sloan tells her of the life the two were meant to have together , Lexie dies with a smile on her face just
as Meredith and Yang are approaching . Lexie 's death devastates Meredith , who is still desperately trying to find her husband .
</item 11>

<item 12>
Flight (Grey's Anatomy)
Flight ( Grey 's Anatomy ) - wikipedia Flight ( Grey 's Anatomy ) Jump to : navigation , search `` Flight '' Grey 's Anatomy episode Shepherd 's mangled hand ,
following an aviation accident . Episode no . Season 8 Episode 24 Directed by Rob Corn Written by Shonda Rhimes Featured music `` Featherstone '' `` Graveyard
'' Original air date May 17 , 2012 ( 2012 - 05 - 17 ) Running time 43 minutes Guest appearance ( s ) Jason George as Dr. Ben Warren James LeGros as Jerry
Episode chronology ← Previous `` Migration '' Next → `` Going , Going , Gone '' Grey 's Anatomy ( season 8 ) List of Grey 's Anatomy episodes `` Flight '' is
the twenty - fourth and final episode of the eighth season of the American television medical drama Grey 's Anatomy , and the show 's 172nd episode overall . It
was written by series creator Shonda Rhimes , and directed by Rob Corn . The episode was originally broadcast on the American Broadcasting Company ( ABC ) in
the United States on May 17 , 2012 .
</item 12>

<item 13>
Alex Karev
DVD Verdict . Retrieved September 3 , 2012 . Jump up ^ Rhimes , Shonda ( May 8 , 2009 ) . `` Shonda Rhimes on `` What a Difference a Day Makes '' ... `` . Grey
Matter . American Broadcasting Company . Archived from the original on July 2 , 2013 . Retrieved September 3 , 2013 . Jump up ^ Sepinwall , Alan ( January 19 ,
2007 ) . `` Grey 's Anatomy : Break like the wind '' . What 's Alan Watching . Blogpsot . Retrieved June 13 , 2013 . Jump up ^ Monfette , Chris ( May 29 , 2009
) . `` Grey 's Anatomy : Season 5 Review '' . IGN . Retrieved June 22 , 2012 . General `` Grey 's Anatomy : Episode Recap Guide '' . ABC . Retrieved June 19 ,
2012 . External links ( edit ) Grey 's Anatomy portal Fictional characters portal Grey 's Anatomy at ABC.
</item 13>

<item 14>
Flight (Grey's Anatomy)
Everybody was very accommodating -- the crew , cast . And I opted to stay underneath ( the wreckage ) for the most part over two days rather than trying to get
in and out . '' In regard to the episode , Rhimes commented before it originally aired that it was difficult to write , largely because of the death of a main
character . She compared it to writing the season six finale , by explaining that the former was `` more painful '' to write . After the episode aired , Rhimes
repeated in a tweet that it was hard for her to write the finale , adding : `` I did not enjoy it . It made me sick and it made me sad . '' Rhimes also
explained the departure of Leigh , whose character died after the plane crash , by saying that the two came to an agreement on the decision to kill Lexie ,
after extensive discussion . Speaking of Raver 's departure whose character left Seattle Grace for MEDCOM , Rhimes elaborated that Raver was offered a contract
renewal , but declined . Reception ( edit ) Chyler Leigh 's performance was deemed `` phenomenal '' .
</item 14>

<item 15>
Flight (Grey's Anatomy)
In the episode , six doctors from Seattle Grace Mercy West Hospital who are victims of an aviation accident fight to stay alive , but Dr. Lexie Grey ( Chyler
Leigh ) ultimately dies . Other storylines occur in Seattle where Dr. Richard Webber ( James Pickens , Jr . ) plans his annual dinner for the departing
residents , Dr. Owen Hunt ( Kevin McKidd ) fires Dr. Teddy Altman ( Kim Raver ) , and Dr. Miranda Bailey ( Chandra Wilson ) gets engaged . The episode marked
Leigh 's and Raver 's final appearance to the series . Exterior filming of the accident took place at Big Bear Lake , California . Jason George reprised his
role as a guest star , whereas James LeGros made his first appearance . The episode opened to mixed reviews from television critics , with some criticizing the
death of Lexie , but praising Leigh 's performance , in addition to Ellen Pompeo ( Dr. Meredith Grey ) 's and Eric Dane ( Dr. Mark Sloan ) 's .
</item 15>

<item 16>
Flight (Grey's Anatomy)
Lexie 's death devastates Meredith , who is still desperately trying to find her husband . Eventually , she and Shepherd reunite and they fix his hand as best
as they can . Meanwhile , back at Seattle Grace Mercy West Hospital , no one is aware of what has happened to the other doctors . Dr. Richard Webber ( James
Pickens , Jr . ) prepares the annual dinner for the departing residents , which Dr. Alex Karev ( Justin Chambers ) , Dr. Jackson Avery ( Jesse Williams ) , and
Dr. April Kepner ( Sarah Drew ) are dreading . Avery makes the choice to take a job offer at Tulane Medical Center , and he and Kepner share a moment . Dr. Ben
Warren ( Jason George ) and Dr. Miranda Bailey ( Chandra Wilson ) decide to get married , even though Warren is going to start his surgical internship in Los
Angeles . After realizing Dr. Teddy Altman ( Kim Raver ) was offered a chief position at United States Army Medical Command ( MEDCOM ) and is refusing to leave
Seattle out of loyalty , Dr.
</item 16>

<item 17>
Flight (Grey's Anatomy)
Mark Sloan ) 's . `` Flight '' earned Rhimes an NAACP Image Award nomination and it was also nominated under several categories of Entertainment Weekly 's
finale awards . Upon its initial airing , the episode was viewed in the United States by 11.44 million people , garnered a 4.1 / 11 Nielsen rating / share in
the 18 -- 49 demographic , ranking fourth for the night in terms of viewership , and registering as Thursday 's highest - rated drama . Contents ( hide ) 1 Plot
2 Production 3 Reception 4 References 5 External links Plot ( edit ) After their plane crashes in the woods , Dr. Meredith Grey ( Ellen Pompeo ) , Dr. Lexie
Grey ( Chyler Leigh ) , Dr. Cristina Yang ( Sandra Oh ) , Dr. Arizona Robbins ( Jessica Capshaw ) , Dr. Derek Shepherd ( Patrick Dempsey ) , and Dr. Mark Sloan
( Eric Dane ) desperately fight to stay alive .
</item 17>

<item 18>
Flight (Grey's Anatomy)
Jump up ^ Goldberg , Lesley ( April 26 , 2012 ) . `` ' Grey 's Anatomy 's ' Shonda Rhimes on the Deadly Finale : ' We 're Literally Saying Goodbye to People '
'' . The Hollywood Reporter . Prometheus Global Media . Retrieved July 22 , 2012 . ^ Jump up to : Lee , Ben ( May 18 , 2012 ) . `` ' Grey 's Anatomy ' creator
Shonda Rhimes : ' Finale made me sick and sad ' '' . Digital Spy . Nat Mags . Retrieved July 22 , 2012 . ^ Jump up to : Bibel , Sara ( May 18 , 2012 ) . ``
Thursday Final Ratings : ' American Idol ' , ' Grey 's Anatomy ' , ' 30 Rock ' Adjusted Up ; ' Touch ' , ' Scandal ' Adjusted Dow '' . TV by the Numbers .
Zap2it . Retrieved July 22 , 2012 . ^ Jump up to : Kondolojy , Amanda ( May 11 , 2012 ) .
</item 18>

<item 19>
Flight (Grey's Anatomy)
I mean , how awful was it to watch one of Grey 's longest - running characters pass away so quickly -- and rather unceremoniously ? I get that Ms. Rhimes had to
do what she had to do -- and every show needs to be shaken up once in a while -- but I do n't love that Lexie was the one to die . Could it have been someone
less important somehow ? I guess it would have been too obvious to do Kepner . And you probably just do n't kill off a hottie like Mark Sloan , right ? ''
Stransky also complained about Robbins ' screams at the beginning of the episode , but enjoyed Bailey 's story . In an Entertainment Weekly poll that judged all
the television season finales of the year , Lexie 's death was voted the `` Top Tissue Moment '' , while Robbins ' injured leg and Shepherd 's mangled hand were
voted the `` Most Disturbing Image '' . The ending of the episode was also considered as the `` Best Ending to an Otherwise So - So Season '' .
</item 19>

<item 20>
Flight (Grey's Anatomy)
at 14 : 48 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the
Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 20>
=== END ITEM id=96a4c45bf1bd4f01 ===

=== ITEM id=d6beb73ab14ab949 ===
Gold sentences and facts:
Sentence 0:  The album includes collaborations with Popcaan, Zhu, Leikeli47, Dreezy, Flume and Pell.
  Fact 0.0: The album includes a collaboration with Popcaan.
  Fact 0.1: The album includes a collaboration with Zhu.
  Fact 0.2: The album includes a collaboration with Leikeli47.
  Fact 0.3: The album includes a collaboration with Dreezy.
  Fact 0.4: The album includes a collaboration with Flume.
  Fact 0.5: The album includes a collaboration with Pell.
Sentence 1: Steven Zhu (born 1989), known professionally as Zhu ( or ), is a Chinese American electronic musician and singer who has been active since the beginning of 2014, signed to Mind of a Genius Records and Columbia Records.
  Fact 1.0: Steven Zhu was born in 1989.
  Fact 1.1: Steven Zhu is known professionally as Zhu.
  Fact 1.2: Zhu is a Chinese American electronic musician.
  Fact 1.3: Zhu is a Chinese American singer.
  Fact 1.4: Zhu has been active since the beginning of 2014.
  Fact 1.5: Zhu is signed to Mind of a Genius Records.
  Fact 1.6: Zhu is signed to Columbia Records.

Retrieved items:
<item 1>
CeCe Peniston’s 1998 “Nobody Else,” intended to lead a canceled album, never appeared on its planned compilation; she later released two Silk singles. Cherie
Currie’s 2015 *Reverie* ended a 35-year album gap and was Kim Fowley’s final production; her son finished it after Fowley died. *Young and Wild* compiles Currie
sisters’ recordings and a new song. Their 1980 *Messin’ with the
</item 1>

<item 2>
Method Man
Clifford Smith (born April 1, 1971), better known by his stage name Method Man, is an American rapper, record producer, and actor.

 He is known as a member of the East Coast hip hop collective Wu-Tang Clan.

 He is also one half of the hip hop duo Method Man & Redman.

 He took his stage name from the 1979 film "Method Man".

 In 1996, he won a Grammy Award for Best Rap Performance by a Duo or Group, for "I'll Be There for You/You're All I Need to Get By", with American R&B
singer-songwriter Mary J. Blige.
</item 2>

<item 3>
Asian Kung-Fu Generation
Asian Kung-Fu Generation (アジアン・カンフー・ジェネレーション , Ajian Kanfū Jenerēshon , stylized as ASIAN KUNG-FU GENERATION) is a Japanese alternative rock band formed in
Yokohama, Japan, in 1996.

 For nearly its entire career, the band has consisted of vocalist Masafumi Gotō, guitarist Kensuke Kita, bassist Takahiro Yamada, and drummer Kiyoshi Ijichi.

 Starting out as a college band, Asian Kung-Fu Generation released a series of independent EPs featuring lyrics mostly sung in English.

 In 2002, they released their major-label EP debut "Hōkai Amplifier", from that point singing their lyrics in Japanese.

 The band's musical style is influenced by seminal Western alternative rock acts as well as their own local Japanese indie-rock and punk scene.

 Their songs incorporate various aspects of the genres, most typically expressing fast tempos and prominent power chord guitar riffs in addition to rhythmic
groove and emotional lyrics.
</item 3>

<item 4>
King Electric
King Electric is Chris Isepp and Peter Hartwig.

 They took their first musical attempts at the end of 1980s / beginning 1990s and first met each other at the upcoming and flourishing Viennese techno scene
back in '92.

 While Hartwig was touring with the well known noise-pop band the Basket Boys, Isepp made first attentions as Electro DJ & Producer.
</item 4>

<item 5>
Candy Chen
Candy Chen (陳斯亞 born January 3, 1993) is a dancer, actress, host, singer, rapper and a model.

 She is featured on the Taiwanese variety shows: Blackie's Teenage Club and Blackie Lollipop.

 Candy was a member of the Taiwanese girl group Hey Girl from 2010 to 2011, and a member of from 2013 to 2016.

 She is 1/8th Dutch.

 She changed her name to Chen Yi-Ling in July 2012 to follow her mother's maiden name.

 Her English name becomes Nina Chen.

 In November 2013, she changed her name to Candy Chen (English Name) and Chen Si Ya (Chinese Name).
</item 5>

<item 6>
I Remember (AlunaGeorge album)
I Remember is the second studio album by English electronic music duo AlunaGeorge.

 It was released on 16 September 2016 by Island Records.

 The album includes collaborations with Popcaan, Zhu, Leikeli47, Dreezy, Flume and Pell.

 The album's lead single, "I'm in Control", was released in February 2016, featuring vocals from rapper Popcaan, and peaked at number 39 on the UK Singles
Chart.
</item 6>

<item 7>
The entries cover diverse music milestones: Marc Ribot’s 2005 Albert Ayler tribute, *Spiritual Unity*; comic duo Collins & Harlan, whose 1916 recording helped
introduce “jas,” precursor to “jazz”; and reggae singer Cedric Myton, a Royal Rasses and Congos member whose voice features on *Humanity* and *Heart of the
Congos*. They also describe early Dean Martin, Chico Hamilton, Shelly Manne, and Maynard
</item 7>

<item 8>
Shela moved from band FBI to Avex solo work, Sunny-side Up, and a 2009 comeback. The Breeders’ “Cannonball” reached #44 in the US and #2 on alternative charts.
Mazzy Star formed from Opal, with Hope Sandoval replacing Kendra Smith. Vektroid’s 2011 Macintosh Plus album *Floral Shoppe* popularized vaporwave. Cherushii
was an influential San Francisco producer who died in 2016
</item 8>

<item 9>
Illmind
Ramon Ibanga, Jr., professionally known as Illmind (often stylized as !

llmind) is a Filipino American hip hop producer and educator from Bloomfield, New Jersey.

 He has co-written and produced hip-hop, pop, soul, and electronic music for labels such as Cash Money, Def Jam, and Aftermath, and has worked with artists such
as Andy Mineo, Kanye West, Drake, J. Cole, Dr. Dre, Ludacris, 50 Cent, Ariana Grande, and others.

 His accomplishments in 2016 include production on the new Hamilton Mixtape and Disney's Moana (2016 film), both created by Lin-Manuel Miranda.

 !

llmind has released several studio albums and had a number of songs and albums reach the music charts.

 His most recent album, "Human", is a collaboration with Joell Ortiz, and was released on July 17, 2015.

 Starting in 2008 !

llmind has released the free mixtape series "Blaps, Rhymes & Life," and he operates a producer showcase in New York city called Beats, Love, Alcohol & Party
(B.L.A.P.).
</item 9>

<item 10>
Kid Confucius
Kid Confucius were an eight-piece Australian band from Sydney, Australia.

 They formed in 2001 and have since played well over 400 live shows around the country, including major festivals as well as their own headline shows at venues
such as The Annandale Hotel and The Metro Theatre.

 In 2005 the band released a self-titled album and two singles "Words" and "Skintight."

 The album, a mish-mash of soul, hip-hop, pop and funk, received great critical acclaim, most notably from Rolling Stone who hailed the album as one of the
standout local releases of the year.

 "Words" also enjoyed some solid months of radio and TV play.

 The band released its second album Stripes in 2007 with three singles "Closer", "Last Straw" and "Moment".

 Stripes was the band's attempt at making a Detroit-era Motown soul album and it was quick to earn rave reviews from press around the country as well as a
publishing deal with Mushroom.

 "Moment" has enjoyed good radio play on triple j. Kid Confucius is set to release its third album in October 2008.

 The first single from this album, "Good Luck", is out now.
</item 10>

<item 11>
Reverie (Cherie Currie album)
Reverie is the third full-length studio album by Cherie Currie.

 Released on iTunes March 16, 2015.

 Cherie released the CD version of this album June 5, 2015 on her eBay page cheriecurriedirect.

 There is a 35-year gap between Cherie's last full-length studio album, 1980's Messin' with the Boys (with Marie Currie), and 2015's Reverie.

 This is last studio album Kim Fowley produced before his death.

 Kim helped Cherie release this album to make amends with her after all the money he swindled her out of when she was in the Runaways and for releasing her and
Marie's music on Young and Wild without their approval.

 After Kim's death Cherie's son, Jake Hays, took over producing.
</item 11>

<item 12>
Greg Davis (musician)
Greg Davis is an American electronic musician who has recorded albums drawing from a wide variety of sources, including guitar, field recording, various
world/ethnic/traditional instruments, percussion, and voice, all processed through digital manipulation.

 After years of experience in hip-hop groups, jazz combos, free improvisation, and experimental composition, Davis moved toward computer-based music in 1997.

 At Depaul University in Chicago, he studied classical and jazz guitar alongside composition and jazz studies.

 In 1997, he started his own label, Autumn Records, to release his own music and the music of others.

 Davis moved to Boston in 1999 to pursue a master's degree in composition (which he received in June 2001) while independently immersing himself in the study of
electronic music.

 Since 2001, he has played shows all around the world and released records on a number of different labels.

 He has collaborated with Keith Fullerton Whitman, Ben Vida, Sebastien Roux, Chris Weisman, Steven Hess, Jeph Jerman, Akron/Family, Toby Aronson (as
Harmonizer), and Zach Wallace (as Sun Circle).
</item 12>

<item 13>
Vektroid
Ramona Andra Xavier (born August 19, 1992, known by her primary alias Vektroid) is an American electronic musician from Portland, Oregon.

 She has released music under her primary Vektroid alias, as well as others, such as dstnt, Laserdisc Visions, New Dreams Ltd., Macintosh Plus, Virtual
Information Desk, and PrismCorp Virtual Enterprises.

 Xavier played a prominent role in the popularization of the vaporwave subgenre with the release of her only studio album under her Macintosh Plus alias,
"Floral Shoppe", in 2011.

 The album helped popularize the vaporwave genre throughout the Internet.

 Since then, she has continued to release music through Bandcamp and other online platforms, and has recently collaborated with rapper Siddiq on two albums,
"Midnight Run" and "Palacio Del Rio" (both from 2016).
</item 13>

<item 14>
Ted Kooshian
Ted Kooshian (born October 8, 1961) is an American jazz pianist, keyboardist, and composer, who has performed with Aretha Franklin, Chuck Berry, Marvin
Hamlisch, Sarah Brightman, Il Divo, and Blood, Sweat, and Tears.

 Kooshian has played in many Broadway pit orchestras, and has been a member of the Ed Palermo Big Band since 1994.

 Originally from San Jose, California, Kooshian has been performing since the 1980s.
</item 14>

<item 15>
BT’s Grammy-nominated *These Hopeful Machines* (2010) was a two-disc electronic album with guest vocalists; it spawned shortened and remix editions.
AlunaGeorge’s *I Remember* (2016) featured several collaborators, and its Popcaan-assisted single “I’m in Control” reached UK No. 39. Berlin’s *Pleasure Victim*
(1982/83), marking Terri Nunn’s return, became their best-selling, platinum-certified
</item 15>

<item 16>
Zhu (musician)
Steven Zhu (born 1989), known professionally as Zhu ( or ), is a Chinese American electronic musician and singer who has been active since the beginning of
2014, signed to Mind of a Genius Records and Columbia Records.

 Until mid-2014, Zhu remained anonymous, asking to be judged by his music alone.

 His debut album, "Generationwhy", was released on 29 July 2016.
</item 16>

<item 17>
Sandy Rothman
Sandy Rothman (born January 30, 1946, Miami, Florida) is a San Francisco Bay Area bluegrass multi-instrumentalist and record producer.

 He plays mandolin, dobro and banjo, and he also sings.

 Rothman was a friend and colleague of Grateful Dead bandleader Jerry Garcia, and a member of the Jerry Garcia Acoustic Band.

 He played bluegrass with Garcia and David Nelson as the Black Mountain Boys in 1964, and has played with Bill Monroe and his Blue Grass Boys, Earl Taylor, Red
Allen, Jimmie Skinner, Larry Sparks, the Kentucky Colonels, Country Joe McDonald, Kathy Kallick and Clarence White, among other musicians.

 He has been described as "one of the chief biscuits when and where bluegrass music is discussed, scribed, or performed in northern California."
</item 17>

<item 18>
Can We Talk
The song has also been covered by a Japanese/Korean singer during June 2008.

 The song became the opening theme to the 2012 sitcom "1600 Penn".

 The song was sampled in hip hop duo Luniz's song "Playa Hata" from their debut album "Operation Stackola".

 The song was sung by 19-year-old Victor Sulfa during the semi-finals on season 3 of "New Zealand Idol" as well as Nikko Smith during the Top 10 round on season
4 of "American Idol".

 The song has been featured on at least two different compilation albums including Disc 14 of "Classic Soul Ballads" entitled "Tender Love" and Volume 6 of
MTV's "Party to Go" compilation albums series entitled "MTV Party to Go 6".
</item 18>

<item 19>
Profiles span hip-hop, pop, rock and electronic music. Method Man is a Wu-Tang Clan rapper and Grammy winner; Mick is a celebrity DJ and entrepreneur; eLDee is
a former Nigerian rapper turned IT consultant; Lil Ru is a South Carolina rapper; J. Cole is a rapper-producer. Others include producers Illmind, Danja, Zach
Crowell and Raleigh Moncrief; performers Luther Campbell, Dappy, Zhu and Daron Jones; and DJ Lance Rock. Albums
</item 19>

<item 20>
Cherushii
Cherushii (Chelsea Faith Dolan) (September 14, 1983 – December 2, 2016) was an American electronic music producer, DJ, live performer, and radio host based in
San Francisco.

 Influenced by house music, Detroit techno, and disco, she released several recordings on the independent dance music label 100% Silk, including "Queen of
Cups", "Far Away So Close", and "Memory of Water", reissued in 2017.

 KQED named Cherushii's album "Meow Wolf’s Arcade Soundtracks: Wiggy’s Plasma Plex" one of the 10 best bay area albums of 2016.

 While Cherushii has received little recognition from mainstream media, her music is of enormous influence in the underground music scene.

 Fellow electronic musician Maria Minerva has called Cherushii criminally underrated.
</item 20>
=== END ITEM id=d6beb73ab14ab949 ===
