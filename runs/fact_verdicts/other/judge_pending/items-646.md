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

=== ITEM id=765e72af79473f2d ===
Gold sentences and facts:
Sentence 0: The term `` spirit '' in reference to alcohol stems from Middle Eastern alchemy . These alchemists were more concerned with medical elixirs than with transmuting lead into gold . The vapor given off and collected during an alchemical process ( as with distillation of alcohol ) was called a spirit of the original material .
  Fact 0.0: The term spirit used for alcohol stems from Middle Eastern alchemy.
  Fact 0.1: Middle Eastern alchemists were more concerned with medical elixirs than with transmuting lead into gold.
  Fact 0.2: The vapor given off and collected during an alchemical process was called a spirit of the original material.
  Fact 0.3: Distillation of alcohol is an example of such an alchemical process.

Retrieved items:
<item 1>
Distilled beverage
It was previously divided into two types : alcohol abuse and alcohol dependence . In a medical context , alcoholism is said to exist when two or more of the
following conditions is present : a person drinks large amounts over a long time period , has difficulty cutting down , acquiring and drinking alcohol takes up
a great deal of time , alcohol is strongly desired , usage results in not fulfilling responsibilities , usage results in social problems , usage results in
health problems , usage results in risky situations , withdrawal occurs when stopping , and alcohol tolerance has occurred with use . Alcoholism reduces a
person 's life expectancy by around ten years and alcohol use is the third - leading cause of early death in the United States . No professional medical
association recommends that people who are nondrinkers should start drinking wine . While lower quality evidence suggests a cardioprotective effect , no
controlled studies have been completed on the effect of alcohol on the risk of developing heart disease or stroke . Excessive consumption of alcohol can cause
liver cirrhosis and alcoholism . The American Heart Association `` cautions people NOT to start drinking ... if they do not already drink alcohol . Consult your
doctor on the benefits and risks of consuming alcohol in moderation . ''
</item 1>

<item 2>
Distilled beverage
Jump up ^ The Economist : `` Liquid fire - The Arabs discovered how to distil alcohol . They still do it best , say some '' December 18 , 2003 Jump up ^ Forbes
, Robert James ( 1970 ) . A short history of the art of distillation : from the beginnings up to the death of Cellier Blumenthal . BRILL . pp. 57 , 89 . ISBN
978 - 90 - 04 - 00617 - 1 . Retrieved 29 June 2010 . Jump up ^ Sarton , George ( 1975 ) . Introduction to the history of science . R.E. Krieger Pub. Co. p. 145
. Jump up ^ Holmyard , Eric John ( 1990 ) . Alchemy . Courier Dover Publications . p. 53 . Jump up ^ graf-von-katzenelnbogen.com , see entry at Trinkglas . Jump
up ^ `` Flash Point and Fire Point '' . Archived from the original on December 14 , 2010 . Retrieved March 6 , 2011 .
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
Distilled beverage
Thus began the `` national '' drinks of Europe : jenever ( Belgium and the Netherlands ) , gin ( England ) , Schnaps ( Germany ) , grappa ( Italy ) , borovička
( Slovakia ) , horilka ( Ukraine ) , akvavit / snaps ( Scandinavia ) , vodka ( Poland and Russia ) , ouzo ( Greece ) , rakia ( the Balkans ) , and poitín (
Ireland ) . The actual names emerged only in the 16th century , but the drinks were well known prior to then . Government regulation ( edit ) It is legal to
distill beverage alcohol as a hobby for personal use in some countries , including New Zealand and the Netherlands . In the United States , it is illegal to
distill beverage alcohol without a license . In some parts of the U.S. , it is also illegal to sell a still without a license . However , all states allow
unlicensed individuals to make their own beer , and some also allow unlicensed individuals to make their own wine ( although making beer and wine is also
prohibited in some local jurisdictions ) .
</item 4>

<item 5>
Distilled beverage
History of distillation ( edit ) Main article : Distillation Precursors ( edit ) Distillation equipment used by the 3rd century alchemist Zosimos of Panopolis ,
from the Byzantine Greek manuscript Parisinus graces . Distillation was known in the ancient Indian subcontinent , evident from baked clay retorts and receivers
found at Taxila and Charsadda in modern Pakistan , dating back to the early centuries of the Christian era . These `` Gandhara stills '' were only capable of
producing very weak liquor , as there was no efficient means of collecting the vapors at low heat . The Chinese may have independently developed the process in
the early centuries after Christ , during the Eastern Han dynasty . Distilled water was described in the 2nd century AD by Alexander of Aphrodisias . Alchemists
in Roman Egypt were using a distillation alembic or still device in the 3rd century . Freeze distillation involves freezing the alcoholic beverage and then
removing the ice . The freezing technique had limitations in geography and implementation limiting how widely this method was put to use .
</item 5>

<item 6>
Distilled beverage
Forbes , Robert ( 1997 ) . Short History of the Art of Distillation from the Beginnings up to the Death of Cellier Blumenthal . Brill Academic Publishers . ISBN
90 - 04 - 00617 - 6 . Multhauf , Robert ( 1993 ) . The Origins of Chemistry . Gordon & Breach Science Publishers . ISBN 2 - 88124 - 594 - 3 . External links (
edit ) Wikimedia Commons has media related to Distilled beverages . History and Taxonomy of Distilled Spirits ( hide ) Alcoholic drinks History and production
History of alcohol History of alcoholic beverages History of beer History of wine History of Bordeaux wine History of Champagne History of Chianti History of
French wine History of Portuguese wine History of Rioja wine History of Sherry History of South African wine Production Alcohol industry Brewing Distillation
Drinking establishments Fermentation Winemaking Alcoholic drinks Fermented drink Beer Cider Mead Rice wine Sake Wine Other fermented drinks Distilled drink
Brandy Gin Liqueur Rum Tequila Vodka Whisky Other distilled drinks Fortified wine Madeira wine Marsala wine Port wine Sherry Vermouth Other fortified wines
Distilled drinks by
</item 6>

<item 7>
Distilled beverage
November 2013 . Retrieved 9 May 2015 . Jump up ^ Schuckit , MA ( 27 November 2014 ) . `` Recognition and management of withdrawal delirium ( delirium tremens )
'' . The New England Journal of Medicine . 371 ( 22 ) : 2109 -- 13 . doi : 10.1056 / NEJMra1407298 . PMID 25427113 . Jump up ^ Alcohol and Heart Health American
Heart Association Jump up ^ Centers for Disease Control and Prevention . `` General Information on Alcohol Use and Health '' . Retrieved 26 June 2008 . Jump up
^ American Heart Association . `` Alcohol , Wine and Cardiovascular Disease '' . Retrieved 26 June 2008 . Bibliography ( edit ) Blue , Anthony Dias ( 2004 ) .
The Complete Book of Spirits : A Guide to Their History , Production , and Enjoyment . New York : HarperCollins Publishers . ISBN 0 - 06 - 054218 - 7 . Forbes ,
Robert ( 1997 ) .
</item 7>

<item 8>
Distilled beverage
Consult your doctor on the benefits and risks of consuming alcohol in moderation . '' See also ( edit ) Liquor portal Drink portal Absinthe Akvavit Aguardiente
Alcoholic beverage Arak Arrack Awamori Baijiu / Shōchū / Soju Brandy Borovička Cachaça Eau de vie Er guo tou Fenny Freeze distillation Gin ( and Jenever )
Horilka Liquor store List of beverages Mamajuana Mezcal Moonshine Neutral grain spirit Orujo Pálinka Pisco Poitín Rakı Rakia Rum Rượu đế Schnapps Slivovitz
Vodka Whisky Tsikoudia Tsipouro References ( edit ) Jump up ^ `` distilled spirit - alcoholic beverage '' . Encyclopædia Britannica . Jump up ^ E. Gildemeister
and Fr . Hoffman , translated by Edward Kremers ( 1913 ) . The Volatile Oils. 1 . New York : Wiley . p. 203 . Jump up ^ Bryan H. Bunch and Alexander Hellemans (
2004 ) . The History of Science and Technology .
</item 8>

<item 9>
Distilled beverage
The History of Science and Technology . Houghton Mifflin Harcourt . p. 88 . ISBN 0 - 618 - 22123 - 9 . Jump up ^ Marcelin Berthelot Collection des anciens
alchimistes grecs ( 3 vol. , Paris , 1887 -- 1888 , p. 161 ) ^ Jump up to : Irfan Habib ( 2011 ) , Economic History of Medieval India , 1200 - 1500 , page 55 ,
Pearson Education ^ Jump up to : Haw , Stephen G. ( 2006 ) . `` Wine , women and poison '' . Marco Polo in China . Routledge . pp. 147 -- 148 . ISBN 978 - 1 -
134 - 27542 - 7 . Retrieved 2016 - 07 - 10 .
</item 9>

<item 10>
Distilled beverage
These all have a relatively low alcohol content , typically less than 15 % . Brandy is a spirit produced by the distillation of wine , and has an ABV of over 35
% . Other examples of distilled beverages include vodka , baijiu , gin , rum , tequila , mezcal , and whisky . ( Also see list of alcoholic drinks , and liquors
by national origin . ) Contents ( hide ) 1 Nomenclature 2 Etymology 3 History of distillation 3.1 Precursors 3.2 True distillation 3.3 Government regulation 3.4
Microdistilling 4 Flammability 5 Serving 6 Alcohol consumption by country 7 Health effects 7.1 Short - term effects 7.2 Long - term effects 8 See also 9
References 10 Bibliography 11 External links Nomenclature ( edit ) The term spirit refers to a distilled beverage that contains no added sugar and has at least
20 % alcohol by volume ( ABV ) . Distilled beverages bottled with added sugar and added flavorings , such as Grand Marnier , Frangelico , and American schnapps
, are known instead as liqueurs .
</item 10>

<item 11>
Distilled beverage
slivovitz 80 % -- 20 ° C ( 68 ° F ) 90 % or more -- 17 ° C ( 63 ° F ) -- neutral grain spirit Serving ( edit ) See also : Bartending terminology A row of
alcoholic beverages -- in this case , spirits -- in a bar Distilled beverages can be served : Neat -- at room temperature without any additional ingredient ( s
) Up -- shaken or stirred with ice , strained , and served in a stemmed glass . Down -- shaken or stirred with ice , strained , and served in a rocks glass . On
the rocks -- over ice cubes Blended or frozen -- blended with ice With a simple mixer , such as club soda , tonic water , juice , or cola As an ingredient of a
cocktail As an ingredient of a shooter With water With water poured over sugar ( as with absinthe ) Alcohol consumption by country ( edit ) Main article : List
of countries by alcohol consumption The World Health Organization measures and publishes alcohol consumption patterns in different countries . The WHO measures
alcohol consumed by persons 15 years of age or older and reports it on the basis of liters of pure alcohol consumed per capita in a given year in a country .
</item 11>

<item 12>
Distilled beverage
Distilled beverage - wikipedia Distilled beverage Jump to : navigation , search `` Liquor '' redirects here . For sweetened and flavored alcoholic beverages ,
see Liqueur . For the novel series , see Liquor ( novel series ) . An old whiskey still A display of various distilled beverages in a supermarket Some single -
drink distilled beverage bottles available in Germany A distilled beverage , spirit , liquor , hard liquor or hard alcohol is an alcoholic beverage produced by
distillation of liquid drinks made with grains , fruit , or vegetables that have already gone through alcoholic fermentation . The distillation process purifies
the liquid and removes diluting components like water , for the purpose of increasing its proportion of alcohol content ( commonly expressed as alcohol by
volume , ABV ) . As distilled beverages contain significantly more alcohol , they are considered `` harder '' -- in North America , the term hard liquor is used
to distinguish distilled beverages from undistilled ones . As examples , this term does not include beverages such as beer , wine , mead , sake , or cider , as
they are fermented but not distilled . These all have a relatively low alcohol content , typically less than 15 % .
</item 12>

<item 13>
Distilled beverage
Microdistilling ( edit ) Microdistilling ( also known as craft distilling ) began to re-emerge as a trend in the United States following the microbrewing and
craft beer movement in the last decades of the 20th century . In contrast , large - scale distillation facilities were never as dominant in Scotland , so the
tradition of small - scale distillation was never really lost in the Scotch whisky market . Flammability ( edit ) These flaming cocktails illustrate that a
distilled beverage will readily catch fire and burn . See also : Alcohol proof , Flash point , and Fire point Liquor that contains 40 % ABV ( 80 US proof ) will
catch fire if heated to about 26 ° C ( 79 ° F ) and if an ignition source is applied to it . This temperature is called its flash point . The flash point of
pure alcohol is 16.6 ° C ( 61.9 ° F ) , less than average room temperature . The flammability of distilled beverages is applied in the cooking technique Flambé
.
</item 13>

<item 14>
Distilled beverage
A BAC of 0.09 % to 0.25 % causes lethargy , sedation , balance problems and blurred vision . A BAC from 0.18 % to 0.30 % causes profound confusion , impaired
speech ( e.g. , slurred speech ) , staggering , dizziness and vomiting . A BAC from 0.25 % to 0.40 % causes stupor , unconsciousness , anterograde amnesia ,
vomiting , and respiratory depression ( potentially life - threatening ) . Death may occur due to inhalation of vomit ( pulmonary aspiration ) while unconscious
. A BAC from 0.35 % to 0.80 % causes a coma ( unconsciousness ) , life - threatening respiratory depression and possibly fatal alcohol poisoning . As with all
alcoholic beverages , driving under the influence , operating an aircraft or heavy machinery increases the risk of an accident ; as such many countries have
penalties for drunk driving . Long - term effects ( edit ) See also : Long - term effects of alcohol consumption The main active ingredient of distilled spirits
is alcohol , and therefore , the health effects of alcohol apply to spirits .
</item 14>

<item 15>
Distilled beverage
Vodka Liqueurs and infused distilled drinks by ingredients Almond Amaretto Crème de Noyaux Anise Absinthe Arak Hierbas Herbs de Majorca Ouzo Pastis Rakı Sambuca
Blackthorn shrub Patxaran Chocolate Chocolate liqueur Cinnamon Tentura Cloudberry Lakka Coconut Malibu Coffee Kahlúa Tia Maria Egg Advocaat Hazelnut Frangelico
Herbs Aquavit Bénédictine Brennivín Crème de menthe Metaxa Honey Bärenjäger Drambuie Glayva Krupnik Juniper Gin Jenever Orange Campari Cedratine Curaçao Triple
sec Peppers Pertsivka Star anise Sassolino Sugarcane / molasses Charanda Various fruits Crème de banane Crème de cassis Limoncello Schnapps Sloe gin Portals
Liquor Beer Drink Wine WikiProjects Beer Spirits Wine GND : 4182358 - 8 NDL : 00575038 Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Distilled_beverage&oldid=834146170 '' Categories : Distilled drinks Alcohol Distillation Indian inventions
</item 15>

<item 16>
Distilled beverage
Distilled beverages generally have an alcohol concentration higher than 30 % . Beer and wine , which are not distilled beverages , are limited to a maximum
alcohol content of about 20 % ABV , as most yeasts can not reproduce when the concentration of alcohol is above this level ; as a consequence , fermentation
ceases at that point . Etymology ( edit ) The origin of `` liquor '' and its close relative `` liquid '' was the Latin verb liquere , meaning `` to be fluid ''
. According to the Oxford English Dictionary , an early use of the word in the English language , meaning simply `` a liquid '' , can be dated to 1225 . The
first use the OED mentions of its meaning `` a liquid for drinking '' occurred in the 14th century . Its use as a term for `` an intoxicating alcoholic drink ''
appeared in the 16th century . The term `` spirit '' in reference to alcohol stems from Middle Eastern alchemy . These alchemists were more concerned with
medical elixirs than with transmuting lead into gold . The vapor given off and collected during an alchemical process ( as with distillation of alcohol ) was
called a spirit of the original material .
</item 16>

<item 17>
Distilled beverage
The production method was written in code , suggesting that it was being kept secret . In 1437 , `` burned water '' ( brandy ) was mentioned in the records of
the County of Katzenelnbogen in Germany . It was served in a tall , narrow glass called a Goderulffe . Claims upon the origin of specific beverages are
controversial , often invoking national pride , but they are plausible after the 12th century AD , when Irish whiskey and German brandy became available . These
spirits would have had a much lower alcohol content ( about 40 % ABV ) than the alchemists ' pure distillations , and they were likely first thought of as
medicinal elixirs . Consumption of distilled beverages rose dramatically in Europe in and after the mid-14th century , when distilled liquors were commonly used
as remedies for the Black Death . Around 1400 , methods to distill spirits from wheat , barley , and rye beers , a cheaper option than grapes , were discovered
.
</item 17>

<item 18>
Distilled beverage
Health effects ( edit ) Short - term effects ( edit ) Main article : Short - term effects of alcohol This section does not cite any sources . Please help
improve this section by adding citations to reliable sources . Unsourced material may be challenged and removed . ( January 2016 ) ( Learn how and when to
remove this template message ) Distilled spirits contain ethyl alcohol , the same chemical that is present in beer and wine and as such , spirit consumption has
short - term psychological and physiological effects on the user . Different concentrations of alcohol in the human body have different effects on a person .
The effects of alcohol depend on the amount an individual has drunk , the percentage of alcohol in the spirits and the timespan that the consumption took place
, the amount of food eaten and whether an individual has taken other prescription , over-the - counter or street drugs , among other factors . Drinking enough
to cause a blood alcohol concentration ( BAC ) of 0.03 % - 0.12 % typically causes an overall improvement in mood and possible euphoria , increased self -
confidence , and sociability , decreased anxiety , a flushed , red appearance in the face and impaired judgment and fine muscle coordination .
</item 18>

<item 19>
Distilled beverage
wine Madeira wine Marsala wine Port wine Sherry Vermouth Other fortified wines Distilled drinks by ingredients Fruit Apple Applejack Calvados Cashew apple Feni
Coconut Arrack Fig Boukha Grape Armagnac Brandy Cognac Pisco Plum Slivovitz Țuică Pomace Chacha Grappa Marc Orujo Tsikoudia Tsipouro Zivania Various fruits Eau
de vie Himbeergeist Kirschwasser Marillenschnaps Nalewka Pálinka Rakia Schnaps Cereals Barley Irish whiskey Japanese whisky Scotch whisky Maize Bourbon whiskey
Corn whiskey Tennessee whiskey Rice Awamori Cheongju Rice baijiu Shochu Soju Rye Korn Rye whiskey Starka Sorghum Baijiu ( Kaoliang wine ) Multiple grains
American whiskey Canadian whisky Other Agave Mezcal Tequila Buckwheat Buckwheat whisky Shochu Sugarcane or molasses Aguardiente Cachaça Clairin Guaro Rum Seco
Herrerano Tharra Various starches Akvavit Horilka Poitín Shochu Vodka Liqueurs and infused distilled drinks by ingredients Almond Amaretto Crème
</item 19>

<item 20>
Distilled beverage
Retrieved 2016 - 07 - 10 . The earliest possible period seems to be the Eastern Han dynasty ... the most likely period for the beginning of true distillation of
spirits for drinking in China is during the Jin and Southern Song dynasties Jump up ^ Taylor , F. Sherwood ( 1945 ) . `` The Evolution of the Still '' . Annals
of Science . 5 ( 3 ) : 186 . doi : 10.1080 / 00033794500201451 . ISSN 0003 - 3790 . ^ Jump up to : Ahmad Y. al - Hassan ( 2001 ) , Science and Technology in
Islam : Technology and applied sciences , pages 65 - 69 , UNESCO Jump up ^ Hassan , Ahmad Y. `` Alcohol and the Distillation of Wine in Arabic Sources '' .
History of Science and Technology in Islam . Retrieved 2014 - 04 - 19 . Jump up ^ The Economist : `` Liquid fire - The Arabs discovered how to distil alcohol .
</item 20>
=== END ITEM id=765e72af79473f2d ===

=== ITEM id=13f3799cc376c2a1 ===
Gold sentences and facts:
Sentence 0: Vladimir Petrovich Danilevich (Russian: Владимир Петрович Данилевич ; 4 September 1924 — 9 October 2001) was well-known Soviet and Russian Animator: who successfully worked as the film director, the screenwriter, the art director and the animator.
  Fact 0.0: Vladimir Petrovich Danilevich (Russian: Владимир Петрович Данилевич) was born on 4 September 1924.
  Fact 0.1: Vladimir Petrovich Danilevich died on 9 October 2001.
  Fact 0.2: Vladimir Petrovich Danilevich was a well-known Soviet animator.
  Fact 0.3: Vladimir Petrovich Danilevich was a well-known Russian animator.
  Fact 0.4: Vladimir Petrovich Danilevich successfully worked as a film director.
  Fact 0.5: Vladimir Petrovich Danilevich successfully worked as a screenwriter.
  Fact 0.6: Vladimir Petrovich Danilevich successfully worked as an art director.
  Fact 0.7: Vladimir Petrovich Danilevich successfully worked as an animator.
Sentence 1: Wolfgang Becker (born 22 June 1954) is a German film director and writer.
  Fact 1.0: Wolfgang Becker was born on 22 June 1954.
  Fact 1.1: Wolfgang Becker is a German film director.
  Fact 1.2: Wolfgang Becker is a German writer.
Sentence 2:  He is best known to the international audience for his work "Good Bye Lenin!
  Fact 2.0: Wolfgang Becker is best known to the international audience for his work "Good Bye Lenin!".
Sentence 3: " (2003).
  Fact 3.0: "Good Bye Lenin!" is from 2003.

Retrieved items:
<item 1>
The Newcomer in The Cabbage
The Newcomer in The Cabbage (Russian: Пришелец в капусте ) is a 1989 short Soviet Russian stop-motion animation film by Vladimir Danilevich.

 It is the first film of a tetralogy about the adventures of The Newcomer Vaniusha and his friends.

 It was followed by "Vaniusha The Newcomer", "Vaniusha and The Space Pirate" and "Vaniusha and The Giant".
</item 1>

<item 2>
Elem Klimov
Elem Germanovich Klimov (Russian: Эле́м Ге́рманович Кли́мов ; 9 July 1933 – 26 October 2003) was a Soviet Russian film director.

 He studied at VGIK, and was married to film director Larisa Shepitko.

 Klimov is best known in the West for his final film, 1985's "Come and See" ("Иди и смотри"), which follows a teenage boy in German-occupied Belarus during the
German-Soviet War and is often considered one of the greatest war films ever made.

 He also directed dark comedies, children's movies, and historical pictures.
</item 2>

<item 3>
A Student's Song of Heidelberg
A Student's Song of Heidelberg (German:Ein Burschenlied aus Heidelberg) is a 1930 German musical film directed by Karl Hartl and starring Hans Brausewetter,
Betty Bird and Willi Forst.

 It marked Hartl's directoral debut.

 The film is in the tradition of the nostalgic Old Heidelberg.
</item 3>

<item 4>
Good Bye, Lenin!
Good Bye, Lenin!

 is a 2003 German tragicomedy film, directed by Wolfgang Becker.

 The cast includes Daniel Brühl, Katrin Saß, Chulpan Khamatova, and Maria Simon.

 Most scenes were shot at the Karl-Marx-Allee in Berlin and around Plattenbauten near Alexanderplatz.
</item 4>

<item 5>
Stefan Ruzowitzky
Stefan Ruzowitzky (born 25 December 1961) is an Austrian film director and screenwriter.
</item 5>

<item 6>
Graph query row:
entity: Wolfgang Becker
relationship: CREATED_BY
related: Good Bye Lenin!
</item 6>

<item 7>
Vladimir Danilevich
Vladimir Petrovich Danilevich (Russian: Владимир Петрович Данилевич ; 4 September 1924 — 9 October 2001) was well-known Soviet and Russian Animator: who
successfully worked as the film director, the screenwriter, the art director and the animator.
</item 7>

<item 8>
Operetta (film)
Operetta (German: Operette) is a 1940 musical film directed by Willi Forst and starring Forst, Maria Holst and Dora Komar.

 The film was made by Wien-Film, a Vienna-based company set up after Austria had been incorporated into Greater Germany following the 1938 Anschluss.

 It is the first film in director Willi Forst's "Viennese Trilogy" followed by "Vienna Blood" (1942) and "Viennese Girls" (1945).

 The film portrays the life of Franz Jauner (1832–1900), a leading musical figure in the city.

 It is both an operetta film and a Wiener Film.
</item 8>

<item 9>
Devid Striesow
Devid Striesow (born 1 October 1973 in Bergen auf Rügen) is a German actor.

 He starred as "Sturmbannführer Herzog" (Bernhard Krüger) in Stefan Ruzowitzky's 2007 film "The Counterfeiters", which was awarded the Academy Award for Best
Foreign Language Film for that year.
</item 9>

<item 10>
Welcome, or No Trespassing
Welcome, or No Trespassing (Russian: Добро пожаловать, или Посторонним вход воспрещён , "Dobro pozhalovat, ili Postoronnim vkhod vospreshchyon " ) is a Soviet
movie by Elem Klimov made in 1964.

 It is a satirical comedy about the excessive restrictions that children face during their vacation in a Young Pioneer camp, imposed by their masters.

 Most of the actors are children, while the protagonist is the director Dynin, played by Yevgeniy Yevstigneyev.

 The film was selected to be screened in the Cannes Classics section of the 2015 Cannes Film Festival.
</item 10>

<item 11>
Good Bye Lenin! (soundtrack)
Good Bye Lenin!

 is the original soundtrack album of the film of the same title starring Daniel Brühl and Katrin Sass.
</item 11>

<item 12>
The Farewell Party
The Farewell Party (Hebrew: מיתה טובה‎ ‎ Mita Tova) is a 2014 Israeli drama film about the use of a euthanasia device, directed by Tal Granit and Sharon Maymon.

 It was nominated for the Ophir Award for Best Film.

 The film was screened in the Venice Days section of the 71st Venice International Film Festival and has been selected to be screened in the Contemporary World
Cinema section at the 2014 Toronto International Film Festival.

 The film was also screened in the 44th edition of the International Film Festival Rotterdam, reaching the second place in the IFFR audience award.
</item 12>

<item 13>
Dan Ouellette
Giger and Beksinski, and he has been featured in magazines internationally.

 David Bowie commented while looking at Dan's art that he has noticed a strong influence of science fiction on contemporary art.

 Giger saw a different aspect, saying simply "Very bony."

 He grew to adore the cinema of Fellini and later to marvel at Lynch's "Eraserhead".

 Rather than pursue a formal education in the fine arts he chose to study the craft of film making and after college he became a production designer working on
feature films in New York City starting with his work as a production designer for Hal Hartley in 1990 with Trust and then, in 1992, with Simple Men.
</item 13>

<item 14>
Vaniusha The Newcomer
Vaniusha The Newcomer (Russian: Пришелец Ванюша ) is a 1990 Soviet Russian stop-motion animation film by Vladimir Danilevich and Olga Panokina.

 It was produced by Soyuzmultfilm studio.

 <br>The film is about The Friendly Newcomer from another planet.

<br> It is the second film of the tetralogy, which tells about the adventures of The Newcomer Vaniusha and his friends.

 The other three films are "The Newcomer in The Cabbage", "Vaniusha and The Space Pirate" and "Vaniusha and The Giant".
</item 14>

<item 15>
Wolfgang Becker
Wolfgang Becker (born 22 June 1954) is a German film director and writer.

 He is best known to the international audience for his work "Good Bye Lenin!

" (2003).
</item 15>

<item 16>
Farewell (1983 film)
Farewell (Russian: Прощание ) is a 1983 Soviet drama film based on Valentin Rasputin's novel "Farewell to Matyora" and directed by Elem Klimov.
</item 16>

<item 17>
Viennese Girls
Viennese Girls (German:Wiener Mädeln) is a 1945 historical musical film directed by Willi Forst and starring Forst, Anton Edthofer and Judith Holzmeister.

 The film was made by Wien-Film, a Vienna-based company set up after Austria had been incorporated into Greater Germany following the 1938 Anschluss.

 It was the third film in Forst's "Viennese Trilogy" which also included "Operetta" (1940) and "Vienna Blood" (1942).

 The film was finished in 1945, during the closing days of the Second World War.

 This led to severe delays in its release, which eventually took place in 1949 in two separate versions.

 One was released by the Soviet-backed Sovexport in the Eastern Bloc and the other by Forst.
</item 17>

<item 18>
Stefan Walz
Stefan Walz (born 1963) is a Swiss actor.

 His best known role is as Sigmund Jähn in the film "Good Bye, Lenin!

".
</item 18>

<item 19>
Dan Ouellette
Dan Ouellette is an American artist, illustrator, director, author and production designer.

 He began drawing as a child inspired by Escher, Dalí and Moebius.

 His drawings usually begin with very rough sketches and are intended to capture a moment of tension or eroticism.

 His art pushes his audience into areas where people feel less than comfortable, stating that the "US which is so puritanical, our bodies are usually a great
source of anxiety and fear".

 As a production designer, he has designed over fifteen independent feature films in the past decade as well as numerous commercials and music videos.

 He is best known as the director for the music videos "Blue" and "Looking Glass" by The Birthday Massacre, receiving over 4 million combined views on YouTube,
and has directed music videos for the industrial band Android Lust.

 He has done production design for many films over the years including "Chasing Sleep" starring Jeff Daniels.

 Dan's artwork is strongly themed around surrealism and mostly done in pencil.

 As an artist he has exhibited widely.

 He has been published in numerous anthology art books including "Bio-Mannerism" which also features work by H.R.
</item 19>

<item 20>
Aleksandr Ivanovsky
Aleksandr Ivanovsky (1881–1968) was a Russian screenwriter and film director who worked during the Soviet era.

 Ivanovsky was awarded the Stalin Prize in 1941, for his work on the 1940 film "Musical Story".

 His 1944 operetta film "Silva" was one of the most popular releases in the Soviet Union that year.
</item 20>
=== END ITEM id=13f3799cc376c2a1 ===

=== ITEM id=abff051629192baf ===
Gold sentences and facts:
Sentence 0: The 2012 United States Libertarian National Convention, in which delegates of the Libertarian Party (LP) chose the party's nominees for President of the United States and Vice President of the United States in the 2012 general election, was held May 2–6, 2012 in Las Vegas, Nevada at the Red Rock Resort Spa and Casino.
  Fact 0.0: The 2012 United States Libertarian National Convention was a convention of the Libertarian Party (LP).
  Fact 0.1: Delegates of the Libertarian Party chose the party's nominees at the 2012 United States Libertarian National Convention.
  Fact 0.2: The nominees chosen at the 2012 United States Libertarian National Convention were for President of the United States.
  Fact 0.3: The nominees chosen at the 2012 United States Libertarian National Convention were for Vice President of the United States.
  Fact 0.4: The nominees were chosen for the 2012 general election.
  Fact 0.5: The 2012 United States Libertarian National Convention was held May 2-6, 2012.
  Fact 0.6: The 2012 United States Libertarian National Convention was held in Las Vegas, Nevada.
  Fact 0.7: The 2012 United States Libertarian National Convention was held at the Red Rock Resort Spa and Casino.
Sentence 1:  Former Governor of New Mexico Gary Johnson won the presidential nomination on the first ballot.
  Fact 1.0: Gary Johnson is a former Governor of New Mexico.
  Fact 1.1: Gary Johnson won the presidential nomination.
  Fact 1.2: Gary Johnson won the presidential nomination on the first ballot.
Sentence 2: Gary Earl Johnson (born January 1, 1953) is an American businessman, author, and politician.
  Fact 2.0: Gary Earl Johnson was born on January 1, 1953.
  Fact 2.1: Gary Earl Johnson is an American businessman.
  Fact 2.2: Gary Earl Johnson is an American author.
  Fact 2.3: Gary Earl Johnson is an American politician.
Sentence 3:  He was the 29th Governor of New Mexico from 1995 to 2003 as a member of the Republican Party.
  Fact 3.0: Gary Johnson was the 29th Governor of New Mexico.
  Fact 3.1: Gary Johnson was Governor of New Mexico from 1995 to 2003.
  Fact 3.2: Gary Johnson was a member of the Republican Party as Governor of New Mexico.

Retrieved items:
<item 1>
Libertarian National Committee
The Libertarian National Committee (LNC) controls and manages the affairs, properties, and funds of the United States Libertarian Party.

 It is composed of the party officers, five at-large representatives elected every two years at the national convention, and a theoretical maximum of 10
regional representatives.

 The current chair, elected in June 2014, is Nicholas Sarwark.

 The Executive Director is Wes Benedict.
</item 1>

<item 2>
Second inauguration of Ronald Reagan
The second inauguration of Ronald Reagan as President of the United States was held privately on Sunday, January 20, 1985 in the Grand Foyer of the White House,
and publicly the following day, January 21, 1985 at the United States Capitol in Washington, D.C. The inauguration marked the commencement of the second
four-year term of Ronald Reagan as President and of George H. W. Bush as Vice President.
</item 2>

<item 3>
Wayne W. Lambert
The Brigadier General retired from the US Air Force in 1989.

 Lambert also holds an MBA from Chapman College (’76).

 In retirement, Lambert publicly supported U.S. presidential candidate Mitt Romney and U.S. vice presidential candidate Paul Ryan in the 2012 general election.
</item 3>

<item 4>
David Bergland
David Peter Bergland (born June 4, 1935) is an American politician who was the United States Libertarian Party's nominee at the 1983 Libertarian National
Convention for President of the United States in the 1984 presidential election.
</item 4>

<item 5>
Harold Ford Jr.
Harold Eugene Ford Jr. (born May 11, 1970) is an American politician and author who served five terms in the United States House of Representatives as a member
of the Democratic Party from  's 9 congressional district , centered in Memphis, from 1997 to 2007.

 He is the son of former Congressman Harold Ford Sr., who held the same seat for 22 years.

 In 2006, Ford made an unsuccessful bid for the US Senate seat vacated by retiring Bill Frist.

 He is a member of the Ford political family from Memphis.

 Ford was the last chairman of the Democratic Leadership Council (DLC).
</item 5>

<item 6>
William Flynn Martin
William Flynn Martin (born October 4, 1950) is an American energy economist, educator and international diplomat.

 Martin served as Special Assistant to President Reagan for National Security Affairs, Executive Secretary of the National Security Council in the West Wing of
the White House and Deputy Secretary of the Department of Energy during the Ronald Reagan administration.

 He was President of the Council of the University for Peace, appointed to the Council by Secretary General of the United Nations Kofi Annan and served as the
Executive Director of the Republican Platform Committee during the re-election bid of George H.W. Bush.

 He has held senior appointments and advisory positions under several Presidents including: Ronald Reagan, George H.W. Bush and George W. Bush.
</item 6>

<item 7>
Gary Johnson
Gary Earl Johnson (born January 1, 1953) is an American businessman, author, and politician.

 He was the 29th Governor of New Mexico from 1995 to 2003 as a member of the Republican Party.

 He was also the Libertarian Party nominee for President of the United States in the 2012 and 2016 elections.
</item 7>

<item 8>
Mark Hinkle
Mark Hinkle (born January 28, 1951) is an American libertarian activist and businessperson.

 He was the National Chairman of the United States Libertarian Party until 2012.

 He was elected by the delegates of the 2010 Libertarian National Convention in St. Louis, Missouri on May 30, 2010.
</item 8>

<item 9>
History of the United States Republican Party
The Republican Party, also commonly called the GOP (for "Grand Old Party"), is one of the world's oldest extant political parties.

 It is the second oldest existing political party in the United States after its primary rival, the Democratic Party.

 It emerged in 1854 to combat the Kansas–Nebraska Act, an act that dissolved the terms of the Missouri Compromise and allowed slave or free status to be decided
in the territories by popular sovereignty.

 The Party had almost no presence in the Southern United States, but by 1858 in the North it had enlisted former Whigs and former Free Soil Democrats to form
majorities in nearly every Northern state.
</item 9>

<item 10>
Libertarian Party presidential primaries, 2016
The 2016 Libertarian Party presidential primaries and caucuses allowed electors to indicate non-binding preferences for the Libertarian Party's presidential
candidate.

 These differed from the Republican or Democratic presidential primaries and caucuses in that they did not appoint delegates to represent a candidate at the
party's convention to select the party's nominee for the United States presidential election.

 The party's nominee for the 2016 presidential election was chosen directly by registered delegates at the 2016 Libertarian National Convention, which ran from
May 26 to 30, 2016.

 The delegates nominated former New Mexico Governor Gary Johnson and former Massachusetts Governor Bill Weld.
</item 10>

<item 11>
Benjamin A. Rogge
Benjamin A. Rogge (June 18, 1920 – November 17, 1980) was an American economist, college administrator, and libertarian writer, speaker and foundation advisor.

 Rogge received an A.B. degree from Hastings College and an M.A. from the University of Nebraska Lincoln.

 Rogge received his PhD in economics from Northwestern.

 At Wabash College, Rogge taught in the summer Institute for Professional Development, in addition to his usual teaching in economics.

 Rogge co-authored an economics principles textbook with John Van Sickle.

 One strength of the text is the account that it gives of Joseph Schumpeter's process of creative destruction.

 Rogge helped organize a series of lectures by Milton Friedman at Wabash that were eventually developed into Friedman's "Capitalism and Freedom" book.

 Much later, Rogge participated in a brainstorming session for Friedman's Free to Choose television series.

 Liberty Fund was founded with money from Pierre Goodrich, who sought advice from Rogge during the Fund's early years.

 Rogge served for many years as a Liberty Fund trustee.
</item 11>

<item 12>
Libertarian National Convention
The Libertarian National Convention is held every two years by the Libertarian Party (United States) to choose members of the Libertarian National Committee
(LNC), and to conduct other party business.

 In presidential election years, the convention delegates enact a platform and nominate the Libertarian presidential and vice-presidential candidates who then
face the nominees of other parties in the November general election.
</item 12>

<item 13>
James A. Winnefeld Jr.
James Alexander "Sandy" Winnefeld Jr. (born April 24, 1956) is a retired(On Special Mission in Afghanistan).

 United States Navy admiral who served as the ninth Vice Chairman of the Joint Chiefs of Staff from August 4, 2011 to July 31, 2015.

 He previously served as the fourth Commander, U.S. Northern Command (USNORTHCOM) and the 21st Commander, North American Aerospace Defense Command (NORAD) from
May 19, 2010 to August 3, 2011.

 Prior to that, Winnefeld served as Director for Strategic Plans and Policy, The Joint Staff which he concurrently served as the Senior Member, U.S. Delegation
to the U.N. Military Staff Committee.

 His other operational commands include serving as the Commander, U.S. Sixth Fleet and Commander, Allied Joint Command Lisbon.

 As the Vice Chairman of the Joint Chiefs of Staff, Winnefeld was the second highest-ranking officer in the United States Armed Forces, second only to the
Chairman of the Joint Chiefs of Staff.

 In 2015, he retired from the Navy after over 37 years of service.
</item 13>

<item 14>
Bill Clinton
William Jefferson Clinton (born William Jefferson Blythe III; August 19, 1946) is an American politician who served as the 42nd President of the United States
from 1993 to 2001.

 Prior to the presidency, he was the Governor of Arkansas during two separate terms, from 1979 to 1981, and again from 1983 to 1992.

 Before that, he served as Arkansas attorney general, from 1977 to 1979.

 A member of the Democratic Party, Clinton was ideologically a New Democrat and many of his policies reflected a centrist "Third Way" political philosophy.
</item 14>

<item 15>
Richard Ziser
Richard Ziser is a Nevada Real Estate Investor, Socially Conservative Political activist and U.S. Republican Politician.

 He was born June 7, 1953, in Pomona, CA., and has resided in Las Vegas Nevada since 1991.

 He graduated from California State Polytechnic University, Pomona (Cal Poly Pomona) with a BS in Industrial Engineering, 1976; then subsequently from Simon
Greenleaf University in Santa Ana, Ca.

 (now a campus of Trinity International University, with an MA in Christian Apologetics in 1989.
</item 15>

<item 16>
Reagan Democrat
A Reagan Democrat is a traditionally Democratic voter in the United States, referring especially to white working-class Rust Belt residents, who defected from
their party to support Republican President Ronald Reagan in either or both of the 1980 and 1984 elections as well as Republican Presidents George H. W. Bush in
the 1988 election and George W. Bush in either or both of the 2000 and 2004 elections.

 Part of this group also defected to Donald Trump, the Republican candidate in 2016, who won in Pennsylvania, Ohio, Michigan, Wisconsin, and Iowa, all states
that voted for Reagan but went Democratic in 2008 and 2012.
</item 16>

<item 17>
2012 Libertarian National Convention
The 2012 United States Libertarian National Convention, in which delegates of the Libertarian Party (LP) chose the party's nominees for President of the United
States and Vice President of the United States in the 2012 general election, was held May 2–6, 2012 in Las Vegas, Nevada at the Red Rock Resort Spa and Casino.

 Former Governor of New Mexico Gary Johnson won the presidential nomination on the first ballot.

 Retired California state court judge Jim Gray won the vice-presidential nomination, also on the first ballot.

 The convention also chose to replace most of the Libertarian National Committee party officers and members-at-large.
</item 17>

<item 18>
Political positions of Gary Johnson
Gary Johnson was the governor of New Mexico from 1995 to 2003 and ran for president in 2012 and 2016.

 In December 2011 he announced he would pursue the presidential nomination of the Libertarian Party for the 2012 general election.

 The Libertarian National Convention in May, 2012 chose Johnson as the party's candidate.

 In November 2014, Johnson announced he would pursue the presidential nomination of the Libertarian Party for the 2016 general election.

 Johnson has taken positions on many political issues as revealed through his public comments, his gubernatorial record, his Our America Initiative and his
campaigns to win the Republican and Libertarian nominations.
</item 18>

<item 19>
LPRadicals
LPRadicals is a caucus formed in 2006 within the United States Libertarian Party by Susan Hogarth and other party members who opposed removal of much of the
material in the party platform during the 2006 national party convention.

 The caucus lists four points as "key strategic principles in furthering the work of the Libertarian Party toward, as our platform describes it, 'a world set
free in our lifetime'."

 These are: Rights Are Utilitarian, Radical Abolitionism, Principled Populism, and No Particular Order (for removal of government policies).

 The caucus was active at the 2008 and 2010 Libertarian National Conventions.

 The radical caucus was revived and was extraordinarily active during the 2016 Libertarian National Convention.
</item 19>

<item 20>
Gary Johnson presidential campaign, 2012
The 2012 presidential campaign of Gary Johnson, the 29th Governor of New Mexico, was announced on April 21, 2011.

 He declared his candidacy for the 2012 Republican Party nomination for President of the United States.

 On December 28, 2011, Johnson withdrew his candidacy for the Republican nomination, and declared his candidacy for the 2012 presidential nomination of the
Libertarian Party.

 The 2012 Libertarian National Convention was held during the first weekend of May 2012.

 On May 5, 2012, after promoting his libertarian-oriented political positions to delegates, Johnson received the most votes at the convention and became the
official 2012 Libertarian presidential nominee.

 On November 6, 2012, Johnson received just under 1% of the popular vote in the general election, amounting to more than 1.2 million votes, more than double
what the Barr/Root ticket received in 2008.

 This was the most successful result for a third-party presidential candidacy since 2000, and the best in the Libertarian Party's history by vote number at the
time.

 (Johnson ran again in 2016 and received nearly four times his 2012 vote total.)
</item 20>
=== END ITEM id=abff051629192baf ===

=== ITEM id=2c55c2458e093ed8 ===
Gold sentences and facts:
Sentence 0:  He is owner and chef of "Dear.
  Fact 0.0: He is the owner of Dear.
  Fact 0.1: He is the chef of Dear.
Sentence 1:  It airs on JTBC on Mondays at 21:30 (KST) beginning November 17, 2014.
  Fact 1.0: The show airs on JTBC.
  Fact 1.1: The show airs on Mondays at 21:30 (KST).
  Fact 1.2: The show begins airing on November 17, 2014.

Retrieved items:
<item 1>
The Week Show
The Week Show is a television late night talk show sketch comedy program on Bite TV in Canada.

 It originally ran from December 2008 to mid-2010.

 The show is hosted by Matt Chin and Ricky Thompson, who started on an internet late night talk show "My Show with Matt Chin" online in 2001.
</item 1>

<item 2>
Lee Won-il
Lee Won-il (; born December 12, 1979) is a South Korean chef and television personality.

 He is currently a cast member in the variety show "Please Take Care of My Refrigerator".

 He is owner and chef of "Dear.

 bread".
</item 2>

<item 3>
Black (TV series)
Black () is an upcoming fantasy-thriller South Korean television series starring Song Seung-heon, Go Ara, Lee El and Kim Dong-jun.

 It is set to air on OCN starting October 14, 2017 on Saturdays and Sundays at 22:20 (KST) time slot, replacing "Save Me".
</item 3>

<item 4>
Panera Bread
Panera Bread Company is an American chain of bakery-café fast casual restaurants in the United States and Canada.

 Its headquarters are in Sunset Hills, Missouri, a suburb of St. Louis, and operates as Saint Louis Bread Company in the St. Louis metropolitan area.

 Offerings include soups, salads, pasta, sandwiches, specialty drinks, and bakery items.
</item 4>

<item 5>
3rd APAN Star Awards
The 3rd APAN Star Awards () is an awards ceremony for excellence in television in South Korea.

 It was held at the Hall of Jeongsimhwa International Cultural Center, Chungnam National University in Daejeon on November 15, 2014 and hosted by T-ara's Park
So-yeon and Kim Sung-joo.

 The nominees were chosen from 87 Korean dramas that aired from November 1, 2013 to September 2014.
</item 5>

<item 6>
Lee Donghae
Lee Dong-hae (hangul: 이동해; hanja: 李東海; born October 15, 1986) is a South Korean singer, songwriter and actor.

 He is a member of the boy band Super Junior, its subgroup Super Junior-M, and Super Junior-D&E, as well as the dance-centered group SM The Performance.

 He is one of the first four Korean artists to appear on Chinese postage stamps.
</item 6>

<item 7>
The entries cover several *South Park* episodes and seasons: season 21 premiered September 13, 2017, with “White People Renovating Houses,” “Put It Down,” and
“Holiday Special” airing September 13, 20, and 27. Season 2’s “Chickenlover” follows Barbrady learning to read and investigating chicken abuse; “Conjoined Fetus
Lady” features a dodgeball trip to China and a tribute to the school nurse. “Something Wall
</item 7>

<item 8>
Door to Door (Modern Family)
"Door to Door" is the fourth episode of the third season of the American sitcom "Modern Family", and the series' 52nd episode overall.

 "Door to Door" first aired on October 5, 2011, on ABC.

 The episode was written by Bill Wrubel and directed by Chris Koch.
</item 8>

<item 9>
Ms Panda and Mr Hedgehog
Panda and Hedgehog () is a 2012 South Korean romantic comedy television series starring Lee Donghae of Super Junior and Yoon Seung-ah.

 Produced by Song Hae-sung's TV production venture Lion Fish, it aired on Channel A from August 18 to October 7, 2012 on Saturdays and Sundays at 21:55 for 16
episodes.
</item 9>

<item 10>
Cook Representative
Cook Representative (), also known as National Chef Team, is a 2016 South Korean cooking-variety program starring Kim Sung-joo, Ahn Jung-hwan, Kang Ho-dong,
Choi Hyun-seok, Sam Kim, Lee Won-il and, , is the spin-off of "Please Take Care of My Refrigerator".

 It aired on JTBC during Wednesdays at 22:50 (KST) beginning February 17, 2016.

 The series aired its last episode August 10, 2016 after concluding the finals match of the World Championship.
</item 10>

<item 11>
Please Take Care of My Refrigerator
Please Take Care of My Refrigerator () is a 2014 South Korean cooking-variety program starring by many chefs and celebrity guests.

 It airs on JTBC on Mondays at 21:30 (KST) beginning November 17, 2014.
</item 11>

<item 12>
Lee Won-il (born 1979) is a South Korean chef and TV personality, owner-chef of Dear. Bread, and a cast member of *Please Take Care of My Refrigerator*. He also
appeared on its 2016 spin-off *Cook Representative*. The entries describe South Korean crime and thriller films from 2007–2017, including *The Deal*, *The Boys
Who Cried Wolf*, *Deep Trap*, *A Violent Prosecutor*, *Office*, and *Fatal
</item 12>

<item 13>
Hidden Identity (TV series)
Hidden Identity () is a 2015 South Korean television series starring Kim Bum, Park Sung-woong, Yoon So-yi and Lee Won-jong.

 It aired on tvN from June 16 to August 4, 2015 on Mondays and Tuesdays at 23:00 for 16 episodes.
</item 13>

<item 14>
Panera Bread is a U.S.–Canada bakery-café chain headquartered near St. Louis, where it is called Saint Louis Bread Company. Indian entrepreneur Prem Ganapathy
founded Dosa Plaza, growing it to 45 outlets across four countries. Quebec’s independently franchised La Belle Province is sometimes open 24 hours. Gino’s
Hamburgers began in Baltimore in 1957 and relaunched in 2010. West Virginia-based Tudor’s Biscuit World serves breakfast and homestyle
</item 14>

<item 15>
The entries survey radio and television formats, personalities, and programs. Talk radio centers on topical speech, interviews, screened listener calls, and
formats such as political and sports talk; other radio examples include classical-music show *Exploring Music*, request-based *Open House Party*, and
paranormal-focused *Coast to Coast AM*. TV offerings range from talent and game shows to sketch and late-night talk. Notable figures include Graham Norton,
Jimmy Cricket, Gordon Burns, and David Letterman, who hosted
</item 15>

<item 16>
The Return of Chef
"The Return of Chef" is the first episode in the tenth season of the American animated television series "South Park".

 The 140th episode of the series overall, it first aired on Comedy Central in the United States on March 22, 2006.

 The episode was the first after the departure of actor Isaac Hayes, who voiced the character Chef.

 Hayes, a Scientologist, left after a falling-out with the creators over their treatment of Scientology in the previous season's episode "Trapped in the
Closet".

 Scientology has been accused of using brainwashing techniques, and the episode portrays Chef as having been brainwashed.
</item 16>

<item 17>
Baek Jong-won's Food Truck
Baek Jong-won's Food Truck () is a South Korean cooking-variety program which has been broadcast since August 28, 2015.

 The program is currently hosted by Baek Jong-won and Kim Sung-joo, it airs on SBS every Friday at 23:20 (KST).
</item 17>

<item 18>
Two Weeks (The Office)
"Two Weeks" is the twenty-first episode of the fifth season of the television series "The Office", and the 93rd overall episode of the series.

 It originally aired on NBC in the United States on March 26, 2009.

 In this episode, Michael, who has given his two weeks' notice to Dunder Mifflin, tries to convince others in the office to quit and join him in starting a new
paper company.

 Meanwhile, Pam spends her day trying to put together the new photocopier and becomes frustrated with her job.
</item 18>

<item 19>
Open House Party
Open House Party (most of the time, shortened to OHP) is an American radio show hosted on Saturday and Sunday nights by Kannon, who also hosts the afternoon
drive slot on 102.9 Now.

 The show promotes itself as "the Biggest Party on the Planet".

 It focuses on playing contemporary hit radio (CHR) music, also known as Top 40.

 The show differentiates itself from most Top 40 because it plays a high rotation of remixes.

 Unlike most radio stations or programs, every song played on OHP is by a listener request, rather than computer systems automatically inserting songs that may
not even be popular anyways.

 The show started in 1987, and was hosted by John Garabedian from September 1987 to January 2017.

 Garabedian created the show, and hosted both Saturday and Sunday nights for a long period of time.

 Open House Party is broadcast on more than 50 stations around the world.
</item 19>

<item 20>
The Deal (2015 film)
The Deal (; lit.

 "Murder Request") is a 2015 South Korean crime thriller film directed by Son Yong-ho.
</item 20>
=== END ITEM id=2c55c2458e093ed8 ===
