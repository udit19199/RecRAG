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

=== ITEM id=f1fdd72764216e49 ===
Gold sentences and facts:
Sentence 0: The term `` spirit '' in reference to alcohol stems from Middle Eastern alchemy . These alchemists were more concerned with medical elixirs than with transmuting lead into gold . The vapor given off and collected during an alchemical process ( as with distillation of alcohol ) was called a spirit of the original material .
  Fact 0.0: The term spirit used for alcohol stems from Middle Eastern alchemy.
  Fact 0.1: Middle Eastern alchemists were more concerned with medical elixirs than with transmuting lead into gold.
  Fact 0.2: The vapor given off and collected during an alchemical process was called a spirit of the original material.
  Fact 0.3: Distillation of alcohol is an example of such an alchemical process.

Retrieved items:
<item 1>
Distilled beverage
Forbes , Robert ( 1997 ) . Short History of the Art of Distillation from the Beginnings up to the Death of Cellier Blumenthal . Brill Academic Publishers . ISBN
90 - 04 - 00617 - 6 . Multhauf , Robert ( 1993 ) . The Origins of Chemistry . Gordon & Breach Science Publishers . ISBN 2 - 88124 - 594 - 3 . External links (
edit ) Wikimedia Commons has media related to Distilled beverages . History and Taxonomy of Distilled Spirits ( hide ) Alcoholic drinks History and production
History of alcohol History of alcoholic beverages History of beer History of wine History of Bordeaux wine History of Champagne History of Chianti History of
French wine History of Portuguese wine History of Rioja wine History of Sherry History of South African wine Production Alcohol industry Brewing Distillation
Drinking establishments Fermentation Winemaking Alcoholic drinks Fermented drink Beer Cider Mead Rice wine Sake Wine Other fermented drinks Distilled drink
Brandy Gin Liqueur Rum Tequila Vodka Whisky Other distilled drinks Fortified wine Madeira wine Marsala wine Port wine Sherry Vermouth Other fortified wines
Distilled drinks by
</item 1>

<item 2>
Distilled beverage
Vodka Liqueurs and infused distilled drinks by ingredients Almond Amaretto Crème de Noyaux Anise Absinthe Arak Hierbas Herbs de Majorca Ouzo Pastis Rakı Sambuca
Blackthorn shrub Patxaran Chocolate Chocolate liqueur Cinnamon Tentura Cloudberry Lakka Coconut Malibu Coffee Kahlúa Tia Maria Egg Advocaat Hazelnut Frangelico
Herbs Aquavit Bénédictine Brennivín Crème de menthe Metaxa Honey Bärenjäger Drambuie Glayva Krupnik Juniper Gin Jenever Orange Campari Cedratine Curaçao Triple
sec Peppers Pertsivka Star anise Sassolino Sugarcane / molasses Charanda Various fruits Crème de banane Crème de cassis Limoncello Schnapps Sloe gin Portals
Liquor Beer Drink Wine WikiProjects Beer Spirits Wine GND : 4182358 - 8 NDL : 00575038 Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Distilled_beverage&oldid=834146170 '' Categories : Distilled drinks Alcohol Distillation Indian inventions
</item 2>

<item 3>
Distilled beverage
Health effects ( edit ) Short - term effects ( edit ) Main article : Short - term effects of alcohol This section does not cite any sources . Please help
improve this section by adding citations to reliable sources . Unsourced material may be challenged and removed . ( January 2016 ) ( Learn how and when to
remove this template message ) Distilled spirits contain ethyl alcohol , the same chemical that is present in beer and wine and as such , spirit consumption has
short - term psychological and physiological effects on the user . Different concentrations of alcohol in the human body have different effects on a person .
The effects of alcohol depend on the amount an individual has drunk , the percentage of alcohol in the spirits and the timespan that the consumption took place
, the amount of food eaten and whether an individual has taken other prescription , over-the - counter or street drugs , among other factors . Drinking enough
to cause a blood alcohol concentration ( BAC ) of 0.03 % - 0.12 % typically causes an overall improvement in mood and possible euphoria , increased self -
confidence , and sociability , decreased anxiety , a flushed , red appearance in the face and impaired judgment and fine muscle coordination .
</item 3>

<item 4>
The passage cites Alcoholics Anonymous’ account that some alcoholics lose control once they begin drinking. It locates the central problem in the mind: they may
be unable to recall past suffering strongly enough to resist drinking, leaving them vulnerable to the first drink. It also lists research on religious
experience in self-help groups and trends in psychotherapy.
</item 4>

<item 5>
Distilled beverage
November 2013 . Retrieved 9 May 2015 . Jump up ^ Schuckit , MA ( 27 November 2014 ) . `` Recognition and management of withdrawal delirium ( delirium tremens )
'' . The New England Journal of Medicine . 371 ( 22 ) : 2109 -- 13 . doi : 10.1056 / NEJMra1407298 . PMID 25427113 . Jump up ^ Alcohol and Heart Health American
Heart Association Jump up ^ Centers for Disease Control and Prevention . `` General Information on Alcohol Use and Health '' . Retrieved 26 June 2008 . Jump up
^ American Heart Association . `` Alcohol , Wine and Cardiovascular Disease '' . Retrieved 26 June 2008 . Bibliography ( edit ) Blue , Anthony Dias ( 2004 ) .
The Complete Book of Spirits : A Guide to Their History , Production , and Enjoyment . New York : HarperCollins Publishers . ISBN 0 - 06 - 054218 - 7 . Forbes ,
Robert ( 1997 ) .
</item 5>

<item 6>
Distilled beverage
History of distillation ( edit ) Main article : Distillation Precursors ( edit ) Distillation equipment used by the 3rd century alchemist Zosimos of Panopolis ,
from the Byzantine Greek manuscript Parisinus graces . Distillation was known in the ancient Indian subcontinent , evident from baked clay retorts and receivers
found at Taxila and Charsadda in modern Pakistan , dating back to the early centuries of the Christian era . These `` Gandhara stills '' were only capable of
producing very weak liquor , as there was no efficient means of collecting the vapors at low heat . The Chinese may have independently developed the process in
the early centuries after Christ , during the Eastern Han dynasty . Distilled water was described in the 2nd century AD by Alexander of Aphrodisias . Alchemists
in Roman Egypt were using a distillation alembic or still device in the 3rd century . Freeze distillation involves freezing the alcoholic beverage and then
removing the ice . The freezing technique had limitations in geography and implementation limiting how widely this method was put to use .
</item 6>

<item 7>
Distilled beverage
Distilled beverages generally have an alcohol concentration higher than 30 % . Beer and wine , which are not distilled beverages , are limited to a maximum
alcohol content of about 20 % ABV , as most yeasts can not reproduce when the concentration of alcohol is above this level ; as a consequence , fermentation
ceases at that point . Etymology ( edit ) The origin of `` liquor '' and its close relative `` liquid '' was the Latin verb liquere , meaning `` to be fluid ''
. According to the Oxford English Dictionary , an early use of the word in the English language , meaning simply `` a liquid '' , can be dated to 1225 . The
first use the OED mentions of its meaning `` a liquid for drinking '' occurred in the 14th century . Its use as a term for `` an intoxicating alcoholic drink ''
appeared in the 16th century . The term `` spirit '' in reference to alcohol stems from Middle Eastern alchemy . These alchemists were more concerned with
medical elixirs than with transmuting lead into gold . The vapor given off and collected during an alchemical process ( as with distillation of alcohol ) was
called a spirit of the original material .
</item 7>

<item 8>
Distilled beverage
These all have a relatively low alcohol content , typically less than 15 % . Brandy is a spirit produced by the distillation of wine , and has an ABV of over 35
% . Other examples of distilled beverages include vodka , baijiu , gin , rum , tequila , mezcal , and whisky . ( Also see list of alcoholic drinks , and liquors
by national origin . ) Contents ( hide ) 1 Nomenclature 2 Etymology 3 History of distillation 3.1 Precursors 3.2 True distillation 3.3 Government regulation 3.4
Microdistilling 4 Flammability 5 Serving 6 Alcohol consumption by country 7 Health effects 7.1 Short - term effects 7.2 Long - term effects 8 See also 9
References 10 Bibliography 11 External links Nomenclature ( edit ) The term spirit refers to a distilled beverage that contains no added sugar and has at least
20 % alcohol by volume ( ABV ) . Distilled beverages bottled with added sugar and added flavorings , such as Grand Marnier , Frangelico , and American schnapps
, are known instead as liqueurs .
</item 8>

<item 9>
Thanksgiving dinner
Spirits or cocktails sometimes may be served before the main meal . On the dinner table , unfermented apple cider ( still or sparkling ) or wine are often
served . Pitchers of sweet tea can often be found on Southern tables . Beaujolais nouveau is sometimes served , and the beverage has been marketed as a
Thanksgiving drink since the producers of the wine ( which is made available only for a short window each year ) set the annual release date to be one week
before Thanksgiving beginning in 1985 . See also ( edit ) List of dining events References ( edit ) Wikimedia Commons has media related to Thanksgiving dinner .
Jump up ^ History.com Staff ( 2009 ) , `` History of Thanksgiving '' , History , A + E Networks , archived from the original on January 21 , 2018 , retrieved
November 12 , 2017 Jump up ^ Sifton , Sam ( November 15 , 2016 ) , `` The American Thanksgiving '' , New York Times , retrieved November 12 , 2017 Jump up ^
Dickson , James G. ( 1992 ) . The Wild Turkey : Biology and Management . National Wild Turkey Federation .
</item 9>

<item 10>
Distilled beverage
A BAC of 0.09 % to 0.25 % causes lethargy , sedation , balance problems and blurred vision . A BAC from 0.18 % to 0.30 % causes profound confusion , impaired
speech ( e.g. , slurred speech ) , staggering , dizziness and vomiting . A BAC from 0.25 % to 0.40 % causes stupor , unconsciousness , anterograde amnesia ,
vomiting , and respiratory depression ( potentially life - threatening ) . Death may occur due to inhalation of vomit ( pulmonary aspiration ) while unconscious
. A BAC from 0.35 % to 0.80 % causes a coma ( unconsciousness ) , life - threatening respiratory depression and possibly fatal alcohol poisoning . As with all
alcoholic beverages , driving under the influence , operating an aircraft or heavy machinery increases the risk of an accident ; as such many countries have
penalties for drunk driving . Long - term effects ( edit ) See also : Long - term effects of alcohol consumption The main active ingredient of distilled spirits
is alcohol , and therefore , the health effects of alcohol apply to spirits .
</item 10>

<item 11>
Distilled beverage
Distilled beverage - wikipedia Distilled beverage Jump to : navigation , search `` Liquor '' redirects here . For sweetened and flavored alcoholic beverages ,
see Liqueur . For the novel series , see Liquor ( novel series ) . An old whiskey still A display of various distilled beverages in a supermarket Some single -
drink distilled beverage bottles available in Germany A distilled beverage , spirit , liquor , hard liquor or hard alcohol is an alcoholic beverage produced by
distillation of liquid drinks made with grains , fruit , or vegetables that have already gone through alcoholic fermentation . The distillation process purifies
the liquid and removes diluting components like water , for the purpose of increasing its proportion of alcohol content ( commonly expressed as alcohol by
volume , ABV ) . As distilled beverages contain significantly more alcohol , they are considered `` harder '' -- in North America , the term hard liquor is used
to distinguish distilled beverages from undistilled ones . As examples , this term does not include beverages such as beer , wine , mead , sake , or cider , as
they are fermented but not distilled . These all have a relatively low alcohol content , typically less than 15 % .
</item 11>

<item 12>
Distilled beverage
Thus began the `` national '' drinks of Europe : jenever ( Belgium and the Netherlands ) , gin ( England ) , Schnaps ( Germany ) , grappa ( Italy ) , borovička
( Slovakia ) , horilka ( Ukraine ) , akvavit / snaps ( Scandinavia ) , vodka ( Poland and Russia ) , ouzo ( Greece ) , rakia ( the Balkans ) , and poitín (
Ireland ) . The actual names emerged only in the 16th century , but the drinks were well known prior to then . Government regulation ( edit ) It is legal to
distill beverage alcohol as a hobby for personal use in some countries , including New Zealand and the Netherlands . In the United States , it is illegal to
distill beverage alcohol without a license . In some parts of the U.S. , it is also illegal to sell a still without a license . However , all states allow
unlicensed individuals to make their own beer , and some also allow unlicensed individuals to make their own wine ( although making beer and wine is also
prohibited in some local jurisdictions ) .
</item 12>

<item 13>
Distilled beverage
wine Madeira wine Marsala wine Port wine Sherry Vermouth Other fortified wines Distilled drinks by ingredients Fruit Apple Applejack Calvados Cashew apple Feni
Coconut Arrack Fig Boukha Grape Armagnac Brandy Cognac Pisco Plum Slivovitz Țuică Pomace Chacha Grappa Marc Orujo Tsikoudia Tsipouro Zivania Various fruits Eau
de vie Himbeergeist Kirschwasser Marillenschnaps Nalewka Pálinka Rakia Schnaps Cereals Barley Irish whiskey Japanese whisky Scotch whisky Maize Bourbon whiskey
Corn whiskey Tennessee whiskey Rice Awamori Cheongju Rice baijiu Shochu Soju Rye Korn Rye whiskey Starka Sorghum Baijiu ( Kaoliang wine ) Multiple grains
American whiskey Canadian whisky Other Agave Mezcal Tequila Buckwheat Buckwheat whisky Shochu Sugarcane or molasses Aguardiente Cachaça Clairin Guaro Rum Seco
Herrerano Tharra Various starches Akvavit Horilka Poitín Shochu Vodka Liqueurs and infused distilled drinks by ingredients Almond Amaretto Crème
</item 13>

<item 14>
Distilled beverage
Retrieved 2016 - 07 - 10 . The earliest possible period seems to be the Eastern Han dynasty ... the most likely period for the beginning of true distillation of
spirits for drinking in China is during the Jin and Southern Song dynasties Jump up ^ Taylor , F. Sherwood ( 1945 ) . `` The Evolution of the Still '' . Annals
of Science . 5 ( 3 ) : 186 . doi : 10.1080 / 00033794500201451 . ISSN 0003 - 3790 . ^ Jump up to : Ahmad Y. al - Hassan ( 2001 ) , Science and Technology in
Islam : Technology and applied sciences , pages 65 - 69 , UNESCO Jump up ^ Hassan , Ahmad Y. `` Alcohol and the Distillation of Wine in Arabic Sources '' .
History of Science and Technology in Islam . Retrieved 2014 - 04 - 19 . Jump up ^ The Economist : `` Liquid fire - The Arabs discovered how to distil alcohol .
</item 14>

<item 15>
Distilled beverage
slivovitz 80 % -- 20 ° C ( 68 ° F ) 90 % or more -- 17 ° C ( 63 ° F ) -- neutral grain spirit Serving ( edit ) See also : Bartending terminology A row of
alcoholic beverages -- in this case , spirits -- in a bar Distilled beverages can be served : Neat -- at room temperature without any additional ingredient ( s
) Up -- shaken or stirred with ice , strained , and served in a stemmed glass . Down -- shaken or stirred with ice , strained , and served in a rocks glass . On
the rocks -- over ice cubes Blended or frozen -- blended with ice With a simple mixer , such as club soda , tonic water , juice , or cola As an ingredient of a
cocktail As an ingredient of a shooter With water With water poured over sugar ( as with absinthe ) Alcohol consumption by country ( edit ) Main article : List
of countries by alcohol consumption The World Health Organization measures and publishes alcohol consumption patterns in different countries . The WHO measures
alcohol consumed by persons 15 years of age or older and reports it on the basis of liters of pure alcohol consumed per capita in a given year in a country .
</item 15>

<item 16>
Distilled beverages (“spirits” or hard liquor) are made by distilling fermented grain, fruit, or vegetable liquids, concentrating alcohol; examples include
brandy, vodka, gin, rum, tequila, and whisky. Unlike beer and wine, they are distilled and usually stronger than 30% ABV. Spirits have no added sugar and at
least 20% ABV; sweetened, flavored versions are liqueurs. Distillation developed across Asia, the Middle East, and Europe, with
</item 16>

<item 17>
Distilled beverage
Jump up ^ The Economist : `` Liquid fire - The Arabs discovered how to distil alcohol . They still do it best , say some '' December 18 , 2003 Jump up ^ Forbes
, Robert James ( 1970 ) . A short history of the art of distillation : from the beginnings up to the death of Cellier Blumenthal . BRILL . pp. 57 , 89 . ISBN
978 - 90 - 04 - 00617 - 1 . Retrieved 29 June 2010 . Jump up ^ Sarton , George ( 1975 ) . Introduction to the history of science . R.E. Krieger Pub. Co. p. 145
. Jump up ^ Holmyard , Eric John ( 1990 ) . Alchemy . Courier Dover Publications . p. 53 . Jump up ^ graf-von-katzenelnbogen.com , see entry at Trinkglas . Jump
up ^ `` Flash Point and Fire Point '' . Archived from the original on December 14 , 2010 . Retrieved March 6 , 2011 .
</item 17>

<item 18>
Distilled beverage
The production method was written in code , suggesting that it was being kept secret . In 1437 , `` burned water '' ( brandy ) was mentioned in the records of
the County of Katzenelnbogen in Germany . It was served in a tall , narrow glass called a Goderulffe . Claims upon the origin of specific beverages are
controversial , often invoking national pride , but they are plausible after the 12th century AD , when Irish whiskey and German brandy became available . These
spirits would have had a much lower alcohol content ( about 40 % ABV ) than the alchemists ' pure distillations , and they were likely first thought of as
medicinal elixirs . Consumption of distilled beverages rose dramatically in Europe in and after the mid-14th century , when distilled liquors were commonly used
as remedies for the Black Death . Around 1400 , methods to distill spirits from wheat , barley , and rye beers , a cheaper option than grapes , were discovered
.
</item 18>

<item 19>
Distilled beverage
The History of Science and Technology . Houghton Mifflin Harcourt . p. 88 . ISBN 0 - 618 - 22123 - 9 . Jump up ^ Marcelin Berthelot Collection des anciens
alchimistes grecs ( 3 vol. , Paris , 1887 -- 1888 , p. 161 ) ^ Jump up to : Irfan Habib ( 2011 ) , Economic History of Medieval India , 1200 - 1500 , page 55 ,
Pearson Education ^ Jump up to : Haw , Stephen G. ( 2006 ) . `` Wine , women and poison '' . Marco Polo in China . Routledge . pp. 147 -- 148 . ISBN 978 - 1 -
134 - 27542 - 7 . Retrieved 2016 - 07 - 10 .
</item 19>

<item 20>
Distilled beverage
Consult your doctor on the benefits and risks of consuming alcohol in moderation . '' See also ( edit ) Liquor portal Drink portal Absinthe Akvavit Aguardiente
Alcoholic beverage Arak Arrack Awamori Baijiu / Shōchū / Soju Brandy Borovička Cachaça Eau de vie Er guo tou Fenny Freeze distillation Gin ( and Jenever )
Horilka Liquor store List of beverages Mamajuana Mezcal Moonshine Neutral grain spirit Orujo Pálinka Pisco Poitín Rakı Rakia Rum Rượu đế Schnapps Slivovitz
Vodka Whisky Tsikoudia Tsipouro References ( edit ) Jump up ^ `` distilled spirit - alcoholic beverage '' . Encyclopædia Britannica . Jump up ^ E. Gildemeister
and Fr . Hoffman , translated by Edward Kremers ( 1913 ) . The Volatile Oils. 1 . New York : Wiley . p. 203 . Jump up ^ Bryan H. Bunch and Alexander Hellemans (
2004 ) . The History of Science and Technology .
</item 20>
=== END ITEM id=f1fdd72764216e49 ===

=== ITEM id=10918acb2f0d1d4c ===
Gold sentences and facts:
Sentence 0: On Earth , Ivan 's Ecto - Morphicons are completely unearthed , and he unleashes them on Angel Grove , ordering the parents to commit suicide at the construction site . Fred , Bulk , Skull and the other kids head to the construction site to save their parents . The Rangers return with their new animal - themed Ninja Zords and destroy one of Ivan 's Ecto - Morphicons . Ivan takes control of the other and battles the Rangers himself . The Rangers lead Ivan into space right into the path of Ryan 's Comet , which destroys him . His destruction breaks the hypnosis and the parents are reunited with their children . The Rangers then use the Great Power to restore the Command Center and resurrect Zordon .
  Fact 0.0: On Earth, Ivan's Ecto-Morphicons are completely unearthed.
  Fact 0.1: Ivan unleashes the Ecto-Morphicons on Angel Grove.
  Fact 0.2: Ivan orders the parents to commit suicide at the construction site.
  Fact 0.3: Fred, Bulk, Skull and the other kids head to the construction site to save their parents.
  Fact 0.4: The Rangers return with their new animal-themed Ninja Zords.
  Fact 0.5: The Rangers destroy one of Ivan's Ecto-Morphicons.
  Fact 0.6: Ivan takes control of the other Ecto-Morphicon.
  Fact 0.7: Ivan battles the Rangers himself.
  Fact 0.8: The Rangers lead Ivan into space, right into the path of Ryan's Comet.
  Fact 0.9: Ryan's Comet destroys Ivan.
  Fact 0.10: Ivan's destruction breaks the hypnosis.
  Fact 0.11: The parents are reunited with their children.
  Fact 0.12: The Rangers use the Great Power to restore the Command Center.
  Fact 0.13: The Rangers use the Great Power to resurrect Zordon.

Retrieved items:
<item 1>
Mighty Morphin Power Rangers: The Movie
Force ( 2002 ) Ninja Storm ( 2003 ) Dino Thunder ( 2004 ) S.P.D.
</item 1>

<item 2>
Mighty Morphin Power Rangers: The Movie
When Fred Kelman , a friend of the Rangers ' , discovers his father missing , he finds him working at the construction site and discovers Ivan 's plans . On
Phaedos , the Rangers are almost killed by the Tengu , but are rescued by Dulcea , Phaedos ' Master Warrior . She initially tells them to leave for their own
safety , but after hearing of Zordon 's plight , she agrees to help them and takes them to an ancient ruined temple where the Rangers will have to overcome
obstacles to acquire the power of the Ninjetti . Dulcea awakens each Rangers ' animal spirit : Aisha is the bear , Rocky is the ape , Billy is the wolf ,
Kimberly is the crane , Adam is the frog and Tommy is the falcon . The Rangers make their way to the Monolith housing the Great Power , defeating its guardians
, and retrieve the Great Power . On Earth , Ivan 's Ecto - Morphicons are completely unearthed , and he unleashes them on Angel Grove , ordering the parents to
commit suicide at the construction site . Fred , Bulk , Skull and the other kids head to the construction site to save their parents .
</item 2>

<item 3>
Mighty Morphin Power Rangers: The Movie
( 2005 ) Episodes Mystic Force ( 2006 ) Episodes Operation Overdrive ( 2007 ) Episodes Jungle Fury ( 2008 ) Episodes RPM ( 2009 ) Episodes Saban Brands Samurai
& Super Samurai ( 2011 -- 2012 ) Season 1 Megaforce & Super Megaforce ( 2013 -- 2014 ) Season 1 Dino Charge & Dino Super Charge ( 2015 -- 2016 ) Season 1 Ninja
Steel & Super Ninja Steel ( 2017 -- 2018 ) Season 1 Beast Morphers ( 2019 ) Films Mighty Morphin Power Rangers : The Movie ( 1995 ) Turbo : A Power Rangers
Movie ( 1997 ) Saban 's Power Rangers ( 2017 ) Web series Power Rangers Hyperforce ( 2017 -- 2018 ) Video games Mighty Morphin Power Rangers ( 1994 ) The Movie
( 1995 ) The Fighting Edition ( 1995 ) Zeo : Battle Racers ( 1996 ) Lightspeed Rescue ( 2000 ) Time Force ( 2001 ) Wild Force ( 2002 ) Ninja Storm ( 2003 ) Dino
Thunder ( 2004
</item 3>

<item 4>
Mighty Morphin Power Rangers: The Movie
Kevin Thomas of the Los Angeles Times thought it was characterized by `` a barrage of spectacular special effects , a slew of fantastic monsters , a ferociously
funny villain -- and , most important , a refreshing lack of pretentiousness . '' Thomas lauded director Bryan Spicer for raising the quality of production
values for a feature film adaptation of the TV series while maintaining a likable `` comic - book look and sense of wonder '' and wholesome high school
characters parents would approve of . Caryn James of The New York Times thought that story-wise , it resembles multiple episodes of the television series
stringed together with slightly better special effects , and that the result was loud , headache - inducing and boring for adults but that children would enjoy
it . James further stated that too much of its running time is spent showing the Rangers without their powers . Roger Ebert gave it only half a star out of a
possible four stars , saying that it is `` as close as you can get to absolute nothing and still have a product to project on the screen , '' comparing it to
synthetic foods in brightly marketed packaging with no nutritional content .
</item 4>

<item 5>
The text contains the title “Mighty Morphin Power Rangers: The Movie,” a “Board of directors” heading, language links, and Wikipedia notices. It gives edit
dates of 13 April 2018 and 12 April 2018 and notes Wikipedia’s CC BY-SA licensing, terms of use, privacy policy, and trademark status. No substantive article
content is included.
</item 5>

<item 6>
Mighty Morphin Power Rangers: The Movie
Unsourced material may be challenged and removed . ( May 2015 ) ( Learn how and when to remove this template message ) Four different video game titles based on
the film were released for the Super NES , Sega Genesis , Game Boy , and Game Gear . Marvel Comics released a comic book adaptation and a photo comic book
adaptation of the film in September 1995 . The comic book was printed with two different covers : one featuring fully morphed Rangers and the other featuring
them in their Ninjetti uniforms . Release ( edit ) In its opening weekend , the film earned $13,104,788 , coming in fourth behind Apollo 13 and holdovers
Pocahontas and Batman Forever . It ultimately grossed $66,433,194 against a $15 million budget , making it a financial success . Critical reception ( edit ) The
film holds a 41 % `` Rotten '' rating based on 34 reviews on the review aggregator website Rotten Tomatoes , though there is no summarized consensus given for
it .
</item 6>

<item 7>
Mighty Morphin Power Rangers: The Movie
For the 2017 film , see Power Rangers ( film ) . Mighty Morphin Power Rangers : The Movie Theatrical release poster Directed by Bryan Spicer Produced by Haim
Saban Shuki Levy Suzanne Todd Screenplay by Arne Olsen Story by John Kamps Arne Olsen Starring Karan Ashley Johnny Yong Bosch Steve Cardenas Jason David Frank
Amy Jo Johnson David Yost Jason Narvy Paul Schrier Paul Freeman Music by Graeme Revell Cinematography Paul Murphy Edited by Wayne Wahrman Production company
Saban Entertainment Toei Company Distributed by 20th Century Fox Release date June 30 , 1995 ( 1995 - 06 - 30 ) Running time 95 minutes Country United States
Language English Budget $15 million Box office $66.4 million Mighty Morphin Power Rangers : The Movie ( also known as Power Rangers : The Movie ) is a 1995
American superhero film based on the television series Mighty Morphin Power Rangers . It stars the ensemble cast of Karan Ashley , Johnny Yong Bosch , Steve
Cardenas , Jason David Frank , Amy Jo Johnson , and David Yost alongside the villains cast from the original series and Paul Freeman as Ivan Ooze .
</item 7>

<item 8>
Mighty Morphin Power Rangers: The Movie
Lord Zedd , Rita Repulsa , Goldar , and Mordant arrive at the construction site and crack open the egg , releasing Ivan Ooze after 6,000 years , a morphological
being who ruled Earth with an iron fist before he was overthrown by Zordon and a group of young warriors . Ivan lays siege to the Rangers ' Command Center and
incapacitates Zordon , robbing the Rangers of their powers . As the Rangers return to the Command Center , they find it destroyed and Zordon dying . Zordon 's
assistant Alpha 5 sends the Rangers to the distant planet Phaedos to obtain the Great Power and save Zordon . On the Moon , Ivan usurps Rita and Zedd , trapping
them in a snow globe , then sends his Tengu warriors to Phaedos and begins building an army . He uses children to bring his ooze to their parents , and it
hypnotizes them into becoming his workforce to dig up his Ecto - Morphicon Titans , twin war machines built during his reign .
</item 8>

<item 9>
Mighty Morphin Power Rangers: The Movie
wikipedia.org/w/index.php?title=Mighty_Morphin_Power_Rangers:_The_Movie&oldid=836236492 '' Categories : 1995 films English - language films 1990s action films
1990s martial arts films 1990s science fiction films 1990s superhero films 20th Century Fox films American films American fantasy adventure films American
children 's adventure films American children 's fantasy films American science fiction action films American superhero films Comets in fiction Directorial
debut films Films based on television series Films scored by Graeme Revell Films set in California Films shot in Queensland Films shot in Sydney Martial arts
science fiction films Mighty Morphin Power Rangers Ninja films Power Rangers films Saban Entertainment films Teen superhero films Mecha films Hidden categories
: Film articles using image size parameter Articles needing additional references from May 2015 All articles needing additional references Talk Contents About
Wikipedia Wikiquote Deutsch Ελληνικά Español Français 한국어 Italiano Bahasa Melayu Nederlands 日本 語 Polski Português Română Русский Suomi Svenska ไทย 7 more Edit
links This page
</item 9>

<item 10>
Released by 20th Century Fox in 1995, Bryan Spicer’s 95-minute superhero film stars the TV Rangers and Paul Freeman as Ivan Ooze. After Ooze escapes a
6,000-year imprisonment, he destroys the Rangers’ powers, incapacitates Zordon, and hypnotizes Angel Grove’s parents. The Rangers travel to Phaedos, gain
Ninjetti powers and new Zords, defeat Ooze, and restore Zordon. Made for $15 million, it grossed
</item 10>

<item 11>
Mighty Morphin Power Rangers: The Movie
He felt that the characters , with the exception of Ivan Ooze , lacked personalities , and that the scenes of monsters rampaging through the city hearkened back
to the worst Japanese monster films . Mick LaSalle of the San Francisco Chronicle found the fights `` only adequately choreographed , '' called the battle in
the climax `` a complete disaster '' and stating that it made no sense in timing , that protagonists were not very intelligent , and the actors playing them
unremarkable . Home media ( edit ) This section does not cite any sources . Please help improve this section by adding citations to reliable sources . Unsourced
material may be challenged and removed . ( May 2015 ) ( Learn how and when to remove this template message ) The film was released on VHS and LaserDisc in late
1995 and then as a double feature with 1997 's Turbo : A Power Rangers Movie on a double - sided DVD in 2001 by 20th Century Fox Home Entertainment . Bonus
features included a theatrical trailer and a `` Making Of '' featurette . The film was then released separately on a single - sided DVD in 2003 .
</item 11>

<item 12>
Mighty Morphin Power Rangers: The Movie
The Pink Ranger David Yost as Billy Cranston , The Blue Ranger Paul Schrier as Farkas `` Bulk '' Bulkmeier Jason Narvy as Eugene `` Skull '' Skullovitch Paul
Freeman as Ivan Ooze Gabrielle Fitzpatrick as Dulcea Nicholas Bell as Zordon Peta - Maree Rixon as Alpha 5 Jean Paul Bell as Mordant Kerry Casey as Goldar Mark
Ginther as Lord Zedd Julia Cortez as Rita Repulsa Jamie Croft as Fred Kelman Paul Goddard and Robert Simper as Construction workers Voices ( edit ) Kerrigan
Mahan as Goldar Robert L. Manahan as Zordon Robert Axelrod as Lord Zedd Barbara Goodson as Rita Repulsa Richard Wood as Alpha 5 Martin G. Metcalf as Mordant
Music ( edit ) See also : Mighty Morphin Power Rangers The Movie : Original Soundtrack Album and Mighty Morphin Power Rangers The Movie : Original Motion
Picture Score Adaptations in other media ( edit ) This section does not cite any sources . Please help improve this section by adding citations to reliable
sources . Unsourced material may be challenged and removed .
</item 12>

<item 13>
Mighty Morphin Power Rangers: The Movie
The New York Times . Retrieved 2010 - 08 - 07 . Jump up ^ `` Mighty Morphin Power Rangers : The Movie '' . RogerEbert.com . June 30 , 1995 . Retrieved 2010 - 08
- 07 . Jump up ^ Lasalle , Mick ( 1995 - 06 - 30 ) . `` Mighty Mindless ' Rangers ' '' . San Francisco Chronicle . Retrieved 2010 - 08 - 25 . External links (
edit ) Mighty Morphin Power Rangers : The Movie on IMDb Power Rangers Media TV series Saban Entertainment Mighty Morphin Power Rangers ( 1993 -- 1995 ; 2010 )
Season 1 2010 re-version Alien Rangers ( 1996 ) Zeo ( 1996 ) Episodes Turbo ( 1997 ) Episodes in Space ( 1998 ) Episodes Lost Galaxy ( 1999 ) Episodes
Lightspeed Rescue ( 2000 ) Episodes Time Force ( 2001 ) Episodes Disney Wild Force ( 2002 ) Episodes Ninja Storm ( 2003 ) Episodes Dino Thunder ( 2004 )
Episodes S.P.D. (
</item 13>

<item 14>
Mighty Morphin Power Rangers: The Movie
P.D. ( 2005 ) Super Legends ( 2007 ) Legacy Wars ( 2017 ) Others `` Day of the Dumpster '' ( series premiere ) `` Go Go Power Rangers '' ( theme song ) `` Power
Rangers '' ( song ) A Rock Adventure World Tour Live on Stage Collectible Card Game Comics Mighty Morphin Justice League / Power Rangers Home video Mighty
Morphin Universe Rangers Planets Races Villains Zords Related articles Cast members Power / Rangers Super Sentai Power Rangers ( South Korea ) Power Rangers
Dino Force Brave Corporate Haim Saban Saban Entertainment Saban Brands Shuki Levy Tony Oliver Disney Bandai Namco Entertainment Bandai Hasbro Related Saban
series VR Troopers Masked Rider Beetleborgs ( Big Bad & Metallix ) Ninja Turtles : The Next Mutation Mystic Knights of Tir Na Nog Related DIC series Superhuman
Samurai Syber - Squad Tattooed Teenage Alien Fighters from Beverly Hills Related Adness series Kamen Rider : Dragon Knight Films directed by Bryan Spicer Mighty
Morphin Power Rangers : The Movie ( 1995 ) McHale 's Navy ( 1997 ) For Richer or Poorer ( 1997 ) Retrieved from `` https://en.
</item 14>

<item 15>
Mighty Morphin Power Rangers: The Movie
The film was then released separately on a single - sided DVD in 2003 . / Blu - ray The film was re-released with different packaging on DVD in 2011 . The film
was then re-released in 2017 in a bundled set with Turbo : A Power Rangers Movie ( this time as two single - sided DVD discs ) to coincide with the reboot film
Power Rangers . References ( edit ) Jump up ^ `` MIGHTY MORPHIN POWER RANGERS ( PG ) ( ! ) '' . British Board of Film Classification . 1995 - 07 - 11 .
Retrieved 2013 - 03 - 19 . ^ Jump up to : Mighty Morphin Power Rangers : The Movie at Box Office Mojo Jump up ^ Gritten , David ( 1995 - 06 - 28 ) . `` Oberon
to Ooze -- It 's All in a Day 's Work '' . The Los Angeles Times . Retrieved 2010 - 08 - 22 . Jump up ^ Dutka , Elaine ( 1995 - 07 - 06 ) .
</item 15>

<item 16>
Mighty Morphin Power Rangers: The Movie
Fred , Bulk , Skull and the other kids head to the construction site to save their parents . The Rangers return with their new animal - themed Ninja Zords and
destroy one of Ivan 's Ecto - Morphicons . Ivan takes control of the other and battles the Rangers himself . The Rangers lead Ivan into space right into the
path of Ryan 's Comet , which destroys him . His destruction breaks the hypnosis and the parents are reunited with their children . The Rangers then use the
Great Power to restore the Command Center and resurrect Zordon . In a mid-credits scene , Goldar briefly lounges in Zedd 's throne being served by Mordant only
to panic when Zedd and Rita appear having been released after Ivan was destroyed . Cast ( edit ) Karan Ashley as Aisha Campbell , The Yellow Ranger Johnny Yong
Bosch as Adam Park , The Black Ranger Steve Cardenas as Rocky DeSantos , The Red Ranger Jason David Frank as Tommy Oliver , The White Ranger Amy Jo Johnson as
Kimberly Hart , The Pink Ranger David Yost as Billy Cranston ,
</item 16>

<item 17>
Mighty Morphin Power Rangers: The Movie
Русский Suomi Svenska ไทย 7 more Edit links This page was last edited on 13 April 2018 , at 14 : 29 . Text is available under the Creative Commons Attribution -
ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark
of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 17>

<item 18>
Mighty Morphin Power Rangers: The Movie
Much like the television season that followed the release , it used concepts from the Japanese Super Sentai series Kyoryu Sentai Zyuranger , Ninja Sentai
Kakuranger . It is the first Power Rangers production from Saban Entertainment not to feature any archived footage from Super Sentai . Filming took place in and
around Sydney and Queensland , Australia . It was released by 20th Century Fox on June 30 , 1995 . The film grossed $66.43 million worldwide , but received
middling and polarizing reviews from critics . Contents ( hide ) 1 Plot 2 Cast 2.1 Voices 3 Music 4 Adaptations in other media 5 Release 5.1 Critical reception
6 Home media 7 References 8 External links Plot ( edit ) The Power Rangers participate with Bulk and Skull in a charity skydive for the Angel Grove observatory
, in anticipation of Ryan 's Comet which is scheduled to pass by in two days . Bulk and Skull miss the target landing zone and accidentally land on a
construction site where a giant egg has been unearthed .
</item 18>

<item 19>
Mighty Morphin Power Rangers: The Movie
Mighty Morphin Power Rangers : the Movie - wikipedia Mighty Morphin Power Rangers : the Movie Jump to : navigation , search `` Power Rangers : The Movie ''
redirects here . For the 2015 fan film , see Power / Rangers . For the 2017 film , see Power Rangers ( film ) .
</item 19>

<item 20>
Mighty Morphin Power Rangers: The Movie
Jump up ^ Dutka , Elaine ( 1995 - 07 - 06 ) . `` The Sky 's the Limit at Box Office Movies : A total of about $154 million in receipts sets a five - day record
. ` Apollo 13 ' is atop the field with $38.5 million '' . The Los Angeles Times . Retrieved 2010 - 10 - 30 . Jump up ^ `` Mighty Morphin Power Rangers : The
Movie ( 1995 ) '' . Rotten Tomatoes . Retrieved 2015 - 12 - 21 . Jump up ^ Thomas , Kevin ( 1995 - 06 - 30 ) . `` A Dazzling Leap From TV to Big Screen for '
Rangers ' '' . Los Angeles Times . Retrieved 2010 - 08 - 22 . Jump up ^ James , Caryn ( 1995 - 06 - 30 ) . `` FILM REVIEW ; For Power Rangers , Bikinis Are Not
The Issue '' . The New York Times . Retrieved 2010 - 08 - 07 .
</item 20>
=== END ITEM id=10918acb2f0d1d4c ===

=== ITEM id=417f06b2fded1825 ===
Gold sentences and facts:
Sentence 0: Cousins Bo ( Seann William Scott ) , Luke ( Johnny Knoxville ) , and Daisy Duke ( Jessica Simpson ) run a moonshine business for their Uncle Jesse ( Willie Nelson ) in Hazzard County , Georgia . The cousins ' primary mode of transportation is an orange 1969 Dodge Charger that the boys affectionately refer to as the `` General Lee '' . Along the way , the family is tormented by corrupt Hazzard County Commissioner Jefferson Davis Hogg , widely known as `` Boss Hogg '' ( Burt Reynolds ) , and his willing but dimwitted henchman , Sheriff Rosco P. Coltrane ( M.C. Gainey ) .
  Fact 0.0: Bo, played by Seann William Scott, is a cousin
  Fact 0.1: Luke, played by Johnny Knoxville, is a cousin
  Fact 0.2: Daisy Duke, played by Jessica Simpson, is a cousin
  Fact 0.3: Bo, Luke, and Daisy Duke run a moonshine business
  Fact 0.4: Bo, Luke, and Daisy Duke run the moonshine business for their Uncle Jesse
  Fact 0.5: Uncle Jesse, played by Willie Nelson, is their uncle
  Fact 0.6: The moonshine business is in Hazzard County, Georgia
  Fact 0.7: The cousins' primary mode of transportation is an orange 1969 Dodge Charger
  Fact 0.8: The boys affectionately refer to the orange 1969 Dodge Charger as the 'General Lee'
  Fact 0.9: The family is tormented by corrupt Hazzard County Commissioner Jefferson Davis Hogg
  Fact 0.10: Jefferson Davis Hogg is widely known as 'Boss Hogg'
  Fact 0.11: Boss Hogg is played by Burt Reynolds
  Fact 0.12: Boss Hogg has a willing but dimwitted henchman, Sheriff Rosco P. Coltrane
  Fact 0.13: Sheriff Rosco P. Coltrane is played by M.C. Gainey
  Fact 0.14: Sheriff Rosco P. Coltrane is willing but dimwitted
Sentence 1: Jessica Simpson as Daisy Duke
  Fact 1.0: Jessica Simpson plays Daisy Duke

Retrieved items:
<item 1>
The Dukes of Hazzard (film)
Controversy ( edit ) Before the release of this film , Warner Bros. reportedly paid $17.5 million to the producer of Moonrunners , the movie that inspired the
television series . This was soon followed by a claim from screenwriter Gy Waldron . The Hollywood Reporter reported that James Best , who portrayed Rosco P.
Coltrane in the original series , filed suit in late July 2011 over royalties he was contracted to receive over spinoffs that `` used his identity '' . Ben
Jones , who played Cooter Davenport in the original series , criticized the film for its emphasis on sexual content , suggesting that the original series was
more family - oriented and not as sexualized . He called for fans of the television series to boycott the film `` unless they clean it up before the August 5th
release date . '' Some have countered that the original series also contained sexual themes , primarily Catherine Bach 's ( Daisy Duke ) much - displayed ``
short shorts '' ( which have become so ubiquitous in American culture that skimpy blue jean cutoff shorts are now often simply called `` Daisy Dukes '' ) .
</item 1>

<item 2>
The Dukes of Hazzard (film)
Worst Picture - lost to Dirty Love Worst Director ( Jay Chandrasekhar ) - lost to John Mallory Asher for Dirty Love Worst Screenplay ( John O'Brien ) - lost to
Jenny McCarthy for Dirty Love Worst Supporting Actor ( Burt Reynolds ) - lost to Hayden Christensen in Star Wars : Episode III -- Revenge of the Sith Worst
Supporting Actress ( Jessica Simpson ) - lost to Paris Hilton in House of Wax Worst Screen Couple ( Jessica Simpson and her Daisy Dukes ) - lost to Nicole
Kidman and Will Ferrell in Bewitched Worst Remake or Sequel - lost to Son of the Mask At the People 's Choice Awards , Simpson won the `` Favorite Song from a
Movie '' award for her cover of Nancy Sinatra 's `` These Boots Are Made For Walkin ' '' . The film was nominated for two MTV Movie Awards , including Best On -
Screen Team ( Johnny Knoxville , Seann William Scott , and Jessica Simpson ) , and Sexiest Performance ( Jessica Simpson ) . Simpson won the Choice Breakout
Female award for her role in the film at the Teen Choice Awards . Controversy ( edit ) Before the release of this film , Warner Bros.
</item 2>

<item 3>
The Dukes of Hazzard (film)
References ( edit ) Jump up ^ `` Johnny Knoxville interview for Dukes Of Hazzard '' . Web.archive.org. 2007 - 12 - 28 . Archived from the original on December
28 , 2007 . Retrieved 2012 - 03 - 20 . Jump up ^ `` Top August Opening Weekends at the Box Office '' . Boxofficemojo.com . Retrieved 2012 - 03 - 20 . Jump up ^
Roger Ebert Reviews The Dukes of Hazzard Jump up ^ `` Ebert and Roeper 's Worst of 2005 '' . Rope Of Silicon.com . Jump up ^ `` Dukes of Hazzard , The ( 2005 )
: Reviews '' . Metacritic . Retrieved 2012 - 03 - 20 . Jump up ^ `` Archived copy '' . Archived from the original on 2013 - 01 - 25 . Retrieved 2012 - 05 - 02 .
Jump up ^ `` ' Dukes of Hazzard ' Sheriff Sues Warner Bros.
</item 3>

<item 4>
The Dukes of Hazzard (film)
www.usatoday.com . January 5 , 2006 . Retrieved 2008 - 07 - 31 . Jump up ^ Wurm , Gerald . `` Dukes of Hazzard , The ( Comparison : Theatrical Cut - Unrated
Edition ) - Movie-Censorship.com '' . www.movie-censorship.com . External links ( edit ) Wikimedia Commons has media related to The Dukes of Hazzard ( film ) .
Wikiquote has quotations related to : The_Dukes_of_Hazzard_ ( film ) The Dukes of Hazzard on IMDb The Dukes of Hazzard at AllMovie The Dukes of Hazzard at Box
Office Mojo The Dukes of Hazzard at Rotten Tomatoes The Dukes of Hazzard at HazzardNet.com The Dukes of Hazzard Episodes Characters Bo Duke Luke Duke Daisy Duke
Sheriff Rosco P. Coltrane Boss Hogg Television films The Dukes of Hazzard : Reunion !
</item 4>

<item 5>
The Dukes of Hazzard (film)
The two race to the farmhouse to cause a distraction to the waiting Hazzard County sheriff 's deputies and Georgia state troopers , while Daisy and Cooter
rescue Jesse and Pauline . Meanwhile , the college girls head to the rally with Sheev to inform the townsfolk about the vote on the strip - mining ordinance .
Because of Sheev 's armadillo hat and lack of pants , no one listens , so Bo leaves for the rally while Luke and Jesse team up to foil the county and state
police who are chasing Bo , interfering with the race . Upon crossing the finish line first , before Billy , the two continue racing back and forth all the way
into town , leading the townsfolk to the courthouse just in time to vote against Boss Hogg 's proposed ordinance . At the courthouse , Daisy takes advantage of
the governor of Georgia 's presence and TV cameras to convince him to pardoning the boys , so Uncle Jesse takes the opportunity to knock out Boss Hogg and gets
a pardon for assaulting a county commissioner at the same time .
</item 5>

<item 6>
The Dukes of Hazzard (film)
It became Simpson 's fifth top - 20 single in the United States and its music video drew some controversy because of its sexual imagery . Both the original Ram
Jam version of `` Black Betty '' , and the Sylvia Massy produced remake by Spiderbait appear in the film . `` If You Want Blood ( You 've Got It ) '' and ``
Shoot to Thrill '' are played by AC / DC . Unrated cut ( edit ) In 2008 , an unrated cut restored changes made to get a PG - 13 rating from the Motion Picture
Association of America . The unrated cut was released on DVD , and included rated and unrated bonus features , including unrated deleted scenes and blooper
scenes . This edition was not rated by the MPAA , but would have unquestionably been rated R for nudity , language , and violent driving stunts . Prequel ( edit
) A prequel to the film , titled The Dukes of Hazzard : The Beginning , was released to television on March 4 , 2007 , and released to DVD on March 13 , 2007 .
</item 6>

<item 7>
The Dukes of Hazzard (film)
wikipedia.org/w/index.php?title=The_Dukes_of_Hazzard_(film)&oldid=838270535 '' Categories : 2005 films English - language films The Dukes of Hazzard films 2000s
buddy films 2000s comedy films 2000s adventure comedy films 2000s road movies American adventure comedy films American action comedy films American buddy films
American road movies Auto racing films Buddy comedy films Films about cousins Films about fraternities and sororities Films based on adaptations Films based on
television series Films directed by Jay Chandrasekhar Films set in Georgia ( U.S.
</item 7>

<item 8>
The Dukes of Hazzard (film)
Gainey as Sheriff Rosco P. Coltrane Michael Weston as Deputy Enos Strate Lynda Carter as Pauline James Roday as Billy Prickett Kevin Heffernan as Derek `` Sheev
'' Sheevington Nikki Griffin as Katie - Lynn Johnson Jacqui Maxwell as Annette Alice Greczyn as Laurie Pullman Junior Brown as The Balladeer ( narrator ) Joe
Don Baker as Governor Jim Applewhite Barry Corbin as Bill Pullman Andrew Prine as Angry Man Randy Orton as Bo Duke ( Stunt double ) Cameos ( edit ) All five
members of the comedy film troupe Broken Lizard make appearances in the film , classified as cameos , except for Kevin Heffernan , who had a larger speaking
role ( Sheev ) . Broken Lizard cameos Steve Lemme appears as Jimmy Pullman , the son of Bill Pullman , in an early car chase scene in which he accidentally
shoots the inside of his father 's truck . Jay Chandrasekhar and Erik Stolhanske reprise their roles as Ramathorn and Rabbit from the Broken Lizard comedy ,
Super Troopers .
</item 8>

<item 9>
The Dukes of Hazzard (film)
The characters are now campus security officers , who give a warning to the Duke boys for driving too slowly . Paul Soter appears as TV newsman Rick Shakely ,
who is reporting from the Hazzard Road Rally . Charlie Finn , who played a dimwitted fast - food employee in Super Troopers , appears as a dimwitted geology
student who assists the Duke boys with the coal samples . Other notable cameos During the bar - fight scene , Indy - car driver A.J. Foyt IV appears as himself
. Bloopers roll under the ending credits , one of which features Rip Taylor interrupting the bedroom scene with Luke and the two college girls . Taylor had
previously appeared with Knoxville in Jackass : The Movie . Production ( edit ) Stunts ( edit ) Knoxville said he was initially reluctant to take on the role ,
but was persuaded by script changes and the presence of Dan Bradley as stunt coordinator and second unit for the car chase scenes . Knoxville praised him ,
saying , `` everyone in Hollywood wants Dan Bradley to shoot their car stuff '' . Locations ( edit ) The majority of the film was shot in and around Clinton ,
Louisiana .
</item 9>

<item 10>
The Dukes of Hazzard (film)
( 1997 ) The Dukes of Hazzard : Hazzard in Hollywood ( 2000 ) Remake films The Dukes of Hazzard ( 2005 ) The Dukes of Hazzard : The Beginning ( 2007 ) Video
games The Dukes of Hazzard Racing for Home Daisy Dukes It Out Return of the General Lee Spin - offs Enos The Dukes See also The General Lee Boar 's Nest Jerry
Rushing `` Theme from The Dukes of Hazzard ( Good Ol ' Boys ) '' Moonrunners Hazard Run Films directed by Jay Chandrasekhar Puddle Cruiser ( 1996 ) Super
Troopers ( 2001 ) Club Dread ( 2004 ) The Dukes of Hazzard ( 2005 ) Beerfest ( 2006 ) Broken Lizard Stands Up ( 2010 ) The Babymakers ( 2012 ) Super Troopers 2
( 2018 ) VIAF : 185752175 LCCN : no2005089888 Retrieved from `` https://en.wikipedia.org/w/index.
</item 10>

<item 11>
The Dukes of Hazzard (film)
Pictures . As in the television series , the film depicts the adventures of cousins Bo , Luke , and Daisy , and their Uncle Jesse , as they outfox crooked
Hazzard County Commissioner Boss Hogg and Sheriff Rosco P. Coltrane . The film was the acting debut of pop singer Jessica Simpson . While financially successful
, the film met with negative reviews from critics . The film was followed by a direct - to - video prequel titled The Dukes of Hazzard : The Beginning ( 2007 )
. Contents ( hide ) 1 Plot 2 Cast 2.1 Cameos 3 Production 3.1 Stunts 3.2 Locations 4 Reception 4.1 Box office 4.2 Critical reception 4.3 Awards 5 Controversy 6
Soundtrack 7 Unrated Cut 8 Prequel 9 References 10 External links Plot ( edit ) Cousins Bo ( Seann William Scott ) , Luke ( Johnny Knoxville ) , and Daisy Duke
( Jessica Simpson ) run a moonshine business for their Uncle Jesse ( Willie Nelson ) in Hazzard County , Georgia .
</item 11>

<item 12>
The Dukes of Hazzard (film)
The Dukes of Hazzard ( film ) - wikipedia The Dukes of Hazzard ( film ) Jump to : navigation , search The Dukes of Hazzard Theatrical release poster Directed by
Jay Chandrasekhar Produced by Bill Gerber Screenplay by John O'Brien Story by John O'Brien Jonathan L. Davis Based on Characters by Gy Waldron Starring Johnny
Knoxville Seann William Scott Jessica Simpson Burt Reynolds Willie Nelson Narrated by Junior Brown Music by Nathan Barr Cinematography Lawrence Sher Edited by
Lee Haxall Myron I. Kerstein Production company Village Roadshow Pictures Distributed by Warner Bros. Pictures Release date August 5 , 2005 ( 2005 - 08 - 05 )
Running time 104 minutes Country United States Language English Budget $50 million Box office $111.1 million The Dukes of Hazzard is a 2005 American buddy
comedy road film based on the television series , The Dukes of Hazzard . The film was directed by Jay Chandrasekhar and released on August 5 , 2005 , by Warner
Bros. Pictures .
</item 12>

<item 13>
The Dukes of Hazzard (film)
Pauline informs the Dukes that Rosco seized another farm on charges , so Bo and Luke investigate a local construction site and find geologic core samples with
the help of bait - shop owner Sheev ( Kevin Heffernan ) . Meanwhile , Coltrane makes arrangements to seize the General Lee as `` evidence '' from the local auto
body shop run by the Dukes ' friend Cooter Davenport ( David Koechner ) , who instead turns the car into a hot rod and applies a new paint job and horn , in
return for finally getting payment for all the work he has done ( `` ... ' cause that 's how this works ... '' ) for the boys in the past . Sheriff 's car at
location in Thousand Oaks , California After retrieving the General Lee before Rosco can , the Dukes go to Atlanta to visit a local university geology lab ,
meeting with Katie - Lynn Johnson ( Nikki Griffin ) , a Hazzard county girl and the Dukes ' love interest , and her Australian roommate Annette ( Jacqui Maxwell
) . At the lab , they discover Boss Hogg 's intentions of turning the county into a strip coal mine .
</item 13>

<item 14>
The Dukes of Hazzard (film)
The cousins ' primary mode of transportation is an orange 1969 Dodge Charger that the boys affectionately refer to as the `` General Lee '' . Along the way ,
the family is tormented by corrupt Hazzard County Commissioner Jefferson Davis Hogg , widely known as `` Boss Hogg '' ( Burt Reynolds ) , and his willing but
dimwitted henchman , Sheriff Rosco P. Coltrane ( M.C. Gainey ) . After Rosco has the General Lee impounded after Bo and Luke 's attempt to run away from a
daughter of one their many moonshine customers , Billy Prickett ( James Roday ) , a famous stock - car driver , enters Hazzard to participate in the rally .
Meanwhile , Rosco plants a fake moonshine still ( `` ' cause he 's too dumb to find the real one '' ) in Uncle Jesse 's barn and seizes the Duke property in the
interest of eminent domain for Boss Hogg , forcing the family to temporarily reside with neighbor and Uncle Jesse 's love - interest , Pauline ( Lynda Carter )
.
</item 14>

<item 15>
The Dukes of Hazzard (film)
Locations ( edit ) The majority of the film was shot in and around Clinton , Louisiana . The street scenes are set in Atlanta , but filmed in the New Orleans
Central Business District , and the university scenes were shot on the campus of Louisiana State University . Reception ( edit ) Box office ( edit ) The film
was number one at the box office its opening weekend and grossed $30.7 million on 3,785 screens . It also had an adjusted - dollar rank of number 24 all - time
for August releases . The film eventually collected $111 million worldwide , although it was much less successful financially outside the United States .
Critical reception ( edit ) Roger Ebert gave the film one star , calling it a `` lame - brained , outdated wheeze '' and wondered that Burt Reynolds ' part in
the film is `` karma-wise ... the second half of what Smokey and the Bandit was the first half of '' . Ebert also named it the second - worst film of the year
and Richard Roeper named it the worst film of 2005 .
</item 15>

<item 16>
The Dukes of Hazzard (film)
According to review aggregator Rotten Tomatoes , 14 % of critics gave the film positive reviews , based on 168 reviews ; the website 's consensus called the
film `` A dumb , goofy , and vacuous adaptation of a TV show where plot is simply an excuse to string together the car chases . '' The film received an average
rating of 33 % on Metacritic based on 36 reviews , indicating `` Generally unfavorable reviews . '' Longtime fans of the original Dukes of Hazzard series were
generally disappointed by the film . Awards ( edit ) At the 26th Golden Raspberry Awards , the film received seven nominations , but did not win any .
</item 16>

<item 17>
The Dukes of Hazzard (film)
The final scene shows a cook - out at the Dukes ' house where Pauline convinces Uncle Jesse , who could not be found because he was `` using the meat smoker ''
, to get up and play the television series ' main theme . Bo and Luke are romantically involved with the girls in the General Lee when they are caught by Luke
's other love - interest Laurie Pullman ( Alice Greczyn ) from the introduction of the film , who proceeds to chase them with a shotgun as they drive away .
During the credits , outtakes from the production of the film are shown . Cast ( edit ) Knoxville and Scott at the premiere Johnny Knoxville as Luke Duke Seann
William Scott as Bo Duke Jessica Simpson as Daisy Duke Burt Reynolds as Boss Hogg Willie Nelson as Uncle Jesse Duke David Koechner as Cooter Davenport M.C.
</item 17>

<item 18>
The Dukes of Hazzard (film)
They are later arrested by Atlanta Police after running from campus police . Back in Hazzard , Daisy learns , with the help of Sheriff 's Deputy Enos Strate (
Michael Weston ) , that Billy Prickett has been hired by Boss Hogg to participate in the rally as a ringer . Boss Hogg then heads to Atlanta , where he informs
the Duke boys , in lock - up , that they are too late to stop him and reveals that the vote on Hogg 's proposition is at the same time as the rally , explaining
Billy Prickett 's involvement . During a transfer from detainment , Daisy helps the boys escape from the patrol car , and they speed home to try to inform the
townsfolk , escaping Atlanta Police , and the Georgia State Patrol after Bo outmaneuvers the city cops . Upon returning home , the Dukes discover that Boss Hogg
and Rosco had taken Uncle Jesse and Pauline hostage , an obvious trap for the boys , and that Billy is in on the scheme because he is ashamed of the town 's low
status .
</item 18>

<item 19>
The Dukes of Hazzard (film)
In a film review , a New York Daily News entertainment columnist said the movie 's sex humor is `` cruder '' than the TV series , but that it is `` nearly
identical to the TV series in ... its ogling of the posterior of cousin Daisy Duke . '' Although initially he commented that he enjoyed the new style of
relationship between the movie versions of Bo and Luke , John Schneider , who played Bo Duke in the original series , was later asked if he saw the film and
said : `` My gosh ... it was terrible ! It was n't Dukes . It was true to whatever it was ; I just do n't know what that was ! '' Soundtrack ( edit ) Main
article : These Boots Are Made for Walkin ' § Jessica Simpson version Jessica Simpson recorded her own version of `` These Boots Are Made for Walkin ' '' ( and
added her own lyrics ) for the soundtrack to the film The Dukes of Hazzard ( 2005 ) . Performed from the point of view of her character in the movie , Simpson
's cover was co-produced by Jimmy Jam and Terry Lewis , and was released as the soundtrack 's first single in 2005 .
</item 19>

<item 20>
The Dukes of Hazzard (film)
Jump up ^ `` ' Dukes of Hazzard ' Sheriff Sues Warner Bros. for Millions in Royalties '' . The Hollywood Reporter. 2011 - 08 - 02 . Retrieved 2011 - 12 - 04 .
Jump up ^ Dukes of Hazzard , Cooter 's Place , archived from the original on 2005 - 07 - 16 Jump up ^ NY Daily News , New York , August 5 , 2005 , archived from
the original on 2005 - 10 - 30 , retrieved September 2009 Check date values in : access - date = ( help ) Jump up ^ Exclusive Interview : John Schneider ,
Moviehole , 2007 - 12 - 28 , archived from the original on 2007 - 12 - 28 Jump up ^ `` Jessica Simpson : Singles Chart History '' . billboard.com . Retrieved
2008 - 08 - 07 . Jump up ^ `` USATODAY.com - Jessica Simpson kicks off People 's Choice Awards '' . www.usatoday.com . January 5 , 2006 .
</item 20>
=== END ITEM id=417f06b2fded1825 ===
