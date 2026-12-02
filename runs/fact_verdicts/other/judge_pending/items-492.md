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

=== ITEM id=b0a21e778ebd45af ===
Gold sentences and facts:
Sentence 0:  Other voice-over roles of his include Dr. Drakken and Motor Ed on "Kim Possible", Brother Blood on "Teen Titans", Aquaman in "", Rico in "The Penguins of Madagascar", and Ogre In "", Niblet on "Pound Puppies", the Scotsman on "Samurai Jack", and Shnitzel on "Chowder".
  Fact 0.0: The unnamed person in this passage has other voice-over roles
  Fact 0.1: The unnamed person voiced Dr. Drakken in Kim Possible
  Fact 0.2: The unnamed person voiced Motor Ed in Kim Possible
  Fact 0.3: The unnamed person voiced Brother Blood in Teen Titans
  Fact 0.4: The unnamed person voiced Aquaman in an unnamed work
  Fact 0.5: The unnamed person voiced Rico in The Penguins of Madagascar
  Fact 0.6: The unnamed person voiced Ogre in an unnamed work
  Fact 0.7: The unnamed person voiced Niblet in Pound Puppies
  Fact 0.8: The unnamed person voiced the Scotsman in Samurai Jack
  Fact 0.9: The unnamed person voiced Shnitzel in Chowder
Sentence 1: Chowder is an American animated television series created by C. H. Greenblatt for Cartoon Network.
  Fact 1.0: Chowder is an American animated television series
  Fact 1.1: Chowder was created by C. H. Greenblatt
  Fact 1.2: Chowder was created for Cartoon Network

Retrieved items:
<item 1>
Kelly Metzger
Kelly Metzger is a Canadian voice and theater actress, born in Edmonton and based in Vancouver, British Columbia.

 After making her debut in the title role of "Anne of Green Gables", she performed on the stage with several Vancouver based theatrical companies.

 After this, she began a career in voice acting.

 Among her more noted voice acting roles are the English voice of Sayu Yagami in the anime series based on the "Death Note" manga, the character of Buttercup in
"Powerpuff Girls Z", the voice of Spitfire in "" (excluding the episode "Sonic Rainboom", where she was voiced by Nicole Oliver), the voice of Nya in the
Cartoon Network series "", and the voice of Sugar Sprinkles and Kora Dixon in "Littlest Pet Shop".

 She also voiced Makena in "".

 Metzger also does the singing voice of the character Gloriosa Daisy in the 2016 film "".
</item 1>

<item 2>
Chowder (TV series)
Chowder is an American animated television series created by C. H. Greenblatt for Cartoon Network.

 The series follows an aspiring young child named Chowder and his day-to-day adventures as an apprentice in Chef Mung Daal's catering company.

 Although he means well, Chowder often finds himself in predicaments due to his perpetual appetite and his nature as a scatterbrain.

 It is animated with both traditional animation as well as short stop motion and puppet sequences that are inter-cut into the episodes, and that run over the
end credits.

 Stop motion sequences are produced by Screen Novelties.

 It is also the first Cartoon Network original series to premiere during Stuart Snyder's tenure as Jim Samples had resigned months before the series premiere.
</item 2>

<item 3>
Codename: Kids Next Door
Codename: Kids Next Door, commonly abbreviated to Kids Next Door or KND, is an American animated television series created by Tom Warburton for Cartoon Network,
and the 13th of the network's "Cartoon Cartoons".

 The series centers on the adventures of five children who operate from a high-tech tree house, fighting against adult and teen villains with advanced 2×4
technology.

 Using their codenames (Numbuh 1, Numbuh 2, Numbuh 3, Numbuh 4, and Numbuh 5), they are Sector V, part of a global organization called the Kids Next Door.
</item 3>

<item 4>
Jerry Beck
Jerry Beck (born February 9, 1955 in New York City) is an American animation historian, author, blogger, and video producer.

 The author and/or editor of several books on classic American animation and classic characters, including "The 50 Greatest Cartoons" (1994), "The Animated
Movie Guide" (2005), "Not Just Cartoons: Nicktoons!"

 (2007), "The Flintstones: The Official Guide to the Cartoon Classic" (2011), "The Hanna-Barbera Treasury: Rare Art Mementos from Your Favorite Cartoon
Classics" (2007), "The SpongeBob SquarePants Experience: A Deep Dive into the World of Bikini Bottom" (2013), "Pink Panther: The Ultimate Guide" (2005), and
"Looney Tunes and Merrie Melodies: A Complete Illustrated Guide to the Warner Bros.

 Cartoons" (with Will Friedwald, 1989) alongside "The 100 Greatest Looney Tunes Cartoons" (2010).

 He is also an authority on the making of modern films, with his books detailing the art of "Mr.
</item 4>

<item 5>
John DiMaggio
John William DiMaggio (born September 4, 1968) is an American voice actor and comedian, known for his gruff voice and for his work as Bender from the television
show "Futurama", Jake the Dog on "Adventure Time", and Marcus Fenix in the hit Xbox video game "Gears Of War".

 Other voice-over roles of his include Dr. Drakken and Motor Ed on "Kim Possible", Brother Blood on "Teen Titans", Aquaman in "", Rico in "The Penguins of
Madagascar", and Ogre In "", Niblet on "Pound Puppies", the Scotsman on "Samurai Jack", and Shnitzel on "Chowder".
</item 5>

<item 6>
Adventure Time
Adventure Time is an American animated television series created by Pendleton Ward for Cartoon Network.

 It follows the adventures of a boy named Finn (voiced by Jeremy Shada) and his best friend and adoptive brother Jake (John DiMaggio)— a dog with the magical
power to change shape and size at will.

 Finn and Jake live in the post-apocalyptic Land of Ooo, where they interact with Princess Bubblegum (Hynden Walch), the Ice King (Tom Kenny), Marceline the
Vampire Queen (Olivia Olson), BMO (Niki Yang), and others.

 The series is based on a 2007 short produced for Nicktoons and Frederator Studios' animation incubator series "Random!

 Cartoons".

 After the short became a viral hit on the Internet, Cartoon Network commissioned a full-length series, which previewed on March 11, 2010, and officially
premiered on April 5, 2010.
</item 6>

<item 7>
Townsend Coleman
Townsend Putnam Coleman III (born May 28, 1954) is an American voice actor who performed in many animated series and TV commercials beginning in the early
1980s.

 Among his most notable roles are Michaelangelo from "Teenage Mutant Ninja Turtles", Wayne Gretzky on "ProStars" and the title character in "Where's Waldo?

" and the eponymous "The Tick" and he also did additional voices in "Dexter's Laboratory", "The Powerpuff Girls", "Adventure Time", "Animaniacs", "The Buzz on
Maggie", "Camp Lazlo", "CatDog", "Catscratch", "Danny Phantom", "Dave the Barbarian", "", "The Fairly OddParents", "Foster's Home for Imaginary Friends",
"Gravity Falls", "Hi Hi Puffy AmiYumi", "", "The Loud House", "The Mighty B!

", "My Life As A Teenage Robot" and "The Replacements" and he also did the voice of Knotty in "" (1992) and he also did additional voices in films "Fantasia
2000" (1999) and "Sing" (2016)
</item 7>

<item 8>
The Itchy &amp; Scratchy Show
(voiced by Alex Rocco, and, later, Hank Azaria), who runs the studio and produces the show.
</item 8>

<item 9>
List of Invader Zim characters
"Invader Zim" is an American animated television series created by Jhonen Vasquez and originally aired on Nickelodeon.

 The recurring cast includes voice actors Richard Steven Horvitz, Rodger Bumpass, Kevin McDonald ("The Kids in the Hall") and John de Lancie ("").

 Vasquez voices parts in the show.

 The show was cancelled early in its run and some episodes were unfinished.

 The show ran for two seasons before its cancellation.
</item 9>

<item 10>
Bosko
Bosko is an animated cartoon character created by animators Hugh Harman and Rudolf Ising.

 Bosko was the first recurring character in Leon Schlesinger's cartoon series, and was the star of 39 "Looney Tunes" shorts released by Warner Bros. He was
voiced by Carman Maxwell, Johnny Murray, and Ruby Dandridge during the 1920s and 1930s, and once by Don Messick during the 1990s.
</item 10>

<item 11>
Harvey Beaks
Harvey Beaks is an American animated television series created by C.H. Greenblatt for Nickelodeon.

 The series premiered on March 28, 2015 following the 2015 Kids' Choice Awards.
</item 11>

<item 12>
Right Now Kapow
Right Now Kapow is an American animated sketch comedy television series produced by Warner Bros.

 Animation for Disney XD.

 It is the first collaboration between Warner Bros.

 Animation and Disney.

 The series premiered on September 19, 2016 and ended on May 31, 2017.

 The series was created by Justin Becker and Marly Halpern-Graser, who previously worked on the Cartoon Network series "Mad".

 Becker also worked on Adult Swim infomercials, and Halpern-Graser also worked on Cartoon Network's "DC Nation".

 The series follows Dog, Candy, Ice Cream, Diamond, Plant, and Moon going on new adventures everyday...and find themselves in mischief.

 Every episode of the series has 3 main parts in every 11-minute segment and other random shorts.

 The series has a style of humor similar to Cartoon Network's previous series, "Mad".
</item 12>

<item 13>
Sherry Alberoni
Sharyn Eileen "Sherry" Alberoni (born December 4, 1946) is an American actress and voice artist.

 Alberoni got her start as a Mouseketeer on the weekday ABC television program "The Mickey Mouse Club".

 As an adult, she became a voice artist for Hanna-Barbera Productions.

 Besides providing voices for numerous incidental characters in series such as "Jeannie", Alberoni is best known as the voice of nasty rich-girl Alexandra Cabot
from "Josie and the Pussycats" , "superhero-in-training" Wendy from the first season of "Super Friends", the heroic robot, Bo in "Mighty Orbots" and
Glumdalclitch in "The Three Worlds of Gulliver".

 In 1971, she starred alongside Patty Andrews in the Sherman Brothers stage musical, "Victory Canteen".
</item 13>

<item 14>
Bill Barretta
William Paul "Bill" Barretta (born June 19, 1964) is an American puppeteer and producer who has been performing with The Muppets since 1991, when he puppeteered
the body of Sinclair family patriarch, Earl Sinclair on "Dinosaurs".

 He later developed several new characters on "Muppets Tonight", including Pepe the King Prawn, Johnny Fiama, Big Mean Carl and Bobo the Bear.

 Along with having his own Muppet characters, Barretta has taken over several of Jim Henson's roles, such as Dr. Teeth, Rowlf the Dog, Mahna Mahna and Swedish
Chef, and briefly took over Jerry Nelson's role of Lew Zealand.

 His film debut as a principal puppeteer was in 1996's "Muppet Treasure Island" as Clueless Morgan.

 In addition, Barretta has produced two of the Muppets' television films, "It's a Very Merry Muppet Christmas Movie" (2002) and "The Muppets' Wizard of Oz"
(2005).

 Barretta also provides additional voices on "Kim Possible".
</item 14>

<item 15>
Jake and the Never Land Pirates
Jake and the Never Land Pirates (also known as Captain Jake and the Never Land Pirates in the fourth season and associated merchandise) is an Annie
Award-winning musical and interactive American children's animated television series shown on Disney Junior.

 It is based on Disney's "Peter Pan" franchise, which in turn is based on the famous book and play by British author J. M. Barrie.

 It is the first Disney Junior original show following the switch from Playhouse Disney.

 It stars Sean Ryan Fox from "Henry Danger", Megan Richie, Jadon Sand, David Arquette, Corey Burton, Jeff Bennett, Loren Hoskins and Dee Bradley Baker.

 The title character Jake was previously voiced by Colin Ford, and then later by Cameron Boyce, while Izzy was voiced for the first three seasons by Madison
Pettis and Cubby was voiced by Jonathan Morgan Heit.

 The series is created by Disney veteran Bobs Gannaway, whose works include another Disney Junior series, "Mickey Mouse Clubhouse", and films such as "Secret of
the Wings", "The Pirate Fairy" and "".

 The last episode aired on November 6, 2016.
</item 15>

<item 16>
Kenny Hotz
Kenneth Joel "Kenny" Hotz is a Canadian comedy writer, producer, director, actor and comedian.

 Hotz is a "South Park" consultant and writer, creator/star of the Comedy Central television show "Kenny vs. Spenny", creator and writer of the FX series
"Testees", and the creator/star of "Kenny Hotz's Triumph of the Will".

 He has received numerous awards for his television work— from the Academy of Canadian Cinema & Television the Gemini Awards and the Canadian Comedy Awards—and
is a multiple-time film festival award-winner.

 He is also an award-winning "Vice" contributor and Gulf war photo-journalist.
</item 16>

<item 17>
Dan Castellaneta
Daniel Louis Castellaneta ( ; born October 29, 1957) is an American actor, voice actor, comedian and screenwriter.

 Noted for his long-running role as Homer Simpson on the animated television series "The Simpsons", he also voices many other characters for the show, including
Abraham "Grampa" Simpson, Barney Gumble, Krusty the Clown, Sideshow Mel, Groundskeeper Willie, Mayor Quimby and Hans Moleman.
</item 17>

<item 18>
Adventure Time (pilot)
"Adventure Time" is an animated short created by Pendleton Ward, as well as the pilot to the Cartoon Network series of the same name.

 The short follows the adventures of Pen (voiced by Zack Shada), a human boy, and his best friend Jake (voiced by John DiMaggio), a dog with magical powers to
change shape and grow and shrink at will.

 In this episode, Pen and Jake have to rescue Princess Bubblegum (voiced by Paige Moss) from the antagonistic Ice King (voiced by John Kassir).
</item 18>

<item 19>
Jerry Beck
Peabody and Sherman", DreamWorks' "Madagascar", and "Bee Movie".

 Beck is also an entertainment industry consultant for TV and home entertainment productions and releases related to classic cartoons and operates the blog
"Cartoon Research."

 He appears frequently as a documentary subject and audio commentator on releases of A&E's "Cartoons Go to War" as well as DVD collections of "Looney Tunes",
"Popeye the Sailor", and "Woody Woodpecker" cartoons, on which he serves as consultant and curator.
</item 19>

<item 20>
Dwight Schultz
William Dwight Schultz (born November 24, 1947) is an American actor and voice artist.

 He is known for his roles as Captain "Howling Mad" Murdock on the 1980s action series "The A-Team", and as Reginald Barclay in "", "" and the film "".

 He is also well known in animation as the mad scientist Dr. Animo in the "Ben 10" series, Chef Mung Daal in the children's cartoon "Chowder", and Eddie the
Squirrel in "CatDog".
</item 20>
=== END ITEM id=b0a21e778ebd45af ===

=== ITEM id=17adf7bf4cd3296e ===
Gold sentences and facts:
Sentence 0: Capital punishment in Australia has been abolished in all jurisdictions . Queensland abolished the death penalty in 1922 . Tasmania did the same in 1968 , the federal government abolished the death penalty in 1973 , with application also in the Australian Capital Territory and the Northern Territory . Victoria did so in 1975 , South Australia in 1976 , and Western Australia in 1984 . New South Wales abolished the death penalty for murder in 1955 , and for all crimes in 1985 . In 2010 , the federal government passed legislation prohibiting the re-establishment of capital punishment by any state or territory . Neither the Commonwealth nor any of the states will extradite or deport a prisoner to another jurisdiction if they will face the death penalty , and police co-operation with other countries which have the death penalty has been questioned .
  Fact 0.0: Capital punishment in Australia has been abolished in all jurisdictions.
  Fact 0.1: Queensland abolished the death penalty in 1922.
  Fact 0.2: Tasmania abolished the death penalty in 1968.
  Fact 0.3: The federal government abolished the death penalty in 1973.
  Fact 0.4: The federal abolition of the death penalty in 1973 applied in the Australian Capital Territory.
  Fact 0.5: The federal abolition of the death penalty in 1973 applied in the Northern Territory.
  Fact 0.6: Victoria abolished the death penalty in 1975.
  Fact 0.7: South Australia abolished the death penalty in 1976.
  Fact 0.8: Western Australia abolished the death penalty in 1984.
  Fact 0.9: New South Wales abolished the death penalty for murder in 1955.
  Fact 0.10: New South Wales abolished the death penalty for all crimes in 1985.
  Fact 0.11: In 2010, the federal government passed legislation prohibiting the re-establishment of capital punishment by any state or territory.
  Fact 0.12: The Commonwealth will not extradite a prisoner to another jurisdiction if the prisoner will face the death penalty.
  Fact 0.13: No state will extradite a prisoner to another jurisdiction if the prisoner will face the death penalty.
  Fact 0.14: The Commonwealth will not deport a prisoner to another jurisdiction if the prisoner will face the death penalty.
  Fact 0.15: No state will deport a prisoner to another jurisdiction if the prisoner will face the death penalty.
  Fact 0.16: Police co-operation with other countries which have the death penalty has been questioned.

Retrieved items:
<item 1>
Capital punishment in Australia
Retrieved 24 April 2017 . Jump up ^ `` Small majority of Australians favour the death penalty for deadly terrorist acts in Australia '' . Roy Morgan . Melbourne
, Vic. : Roy Morgan Research Ltd. 19 September 2014 . Retrieved 3 December 2017 . Sources ^ Death Penalty Abolition Act 1973 Capital Punishment from the
Fremantle Prison site Trends & Issues in Crime and Criminal Justice No. 3 : Capital punishment from the Australian Institute of Criminology Dhakiyarr Wirrpanda
-- Appeal for Justice `` Capital Punishment '' speech by The Ian Callinan , Justice of the High Court of Australia The History of Correctional Services in South
Australia External links ( edit ) `` List of Executions in the State of Victoria '' . Archived from the original on 8 October 2011 . `` The Death Penalty (
Queensland ) '' . Life & Death in the Sunshine State . Archived from the original on 11 May 2015 .
</item 1>

<item 2>
Capital punishment in Australia
Neither the Commonwealth nor any of the states will extradite or deport a prisoner to another jurisdiction if they will face the death penalty . A recent case
involving this was the case of American Gabe Watson , who was convicted of the manslaughter of his wife in North Queensland , and faced capital murder charges
in his home state of Alabama . His deportation was delayed until the government received assurances that he would not be executed if found guilty . New South
Wales ( edit ) The last execution in New South Wales was carried out on 24 August 1939 , when John Trevor Kelly was hanged at Sydney 's Long Bay Correctional
Centre for the murder of Marjorie Constance Sommarlad . New South Wales abolished the death penalty for murder in 1955 , but retained it as a potential penalty
for treason , piracy , and arson in naval dockyards until 1985 . New South Wales was the last Australian State to formally abolish the death penalty for all
crimes .
</item 2>

<item 3>
Capital punishment in Australia
Northern Territory ( edit ) Aborigines who lived in the Northern Territory came under the European law of Australia even though they did not have any contact
with the government . There were several outcries over Aborigines receiving mandatory death sentences for murder , leading to the passage of the Crimes
Ordinance 1934 which allowed for discretionary sentences when both the accused and the victim were Aboriginal . The last execution was a double hanging in 1952
, and the death penalty was abolished 1973 . Public opinion ( edit ) In Australia capital punishment was banned on a state - by - state basis through the 20th
century . Despite the ban , polls have indicated varying support for the reintroduction of the practice . A 2005 Bulletin poll showed that most Australians
supported capital punishment . The Australian National University 's 2007 Electoral Survey found that 44 per cent of people thought the death penalty should be
reintroduced , while only 38 per cent disagreed . In the recent case of the Bali bombers , then prime minister John Howard stated that Australians expected
their execution by Indonesia . On occasion the issue of capital punishment is published in the media or is subject to media and public support and scrutiny .
</item 3>

<item 4>
Capital punishment in Australia
Capital punishment in Australia - wikipedia Capital punishment in Australia Jump to : navigation , search Capital punishment in Australia has been abolished in
all jurisdictions . Queensland abolished the death penalty in 1922 . Tasmania did the same in 1968 , the federal government abolished the death penalty in 1973
, with application also in the Australian Capital Territory and the Northern Territory . Victoria did so in 1975 , South Australia in 1976 , and Western
Australia in 1984 . New South Wales abolished the death penalty for murder in 1955 , and for all crimes in 1985 . In 2010 , the federal government passed
legislation prohibiting the re-establishment of capital punishment by any state or territory . Neither the Commonwealth nor any of the states will extradite or
deport a prisoner to another jurisdiction if they will face the death penalty , and police co-operation with other countries which have the death penalty has
been questioned . The last execution in Australia took place in 1967 , when Ronald Ryan was hanged in Victoria . Between Ryan 's execution in 1967 and 1984 ,
several more people were sentenced to death , but had their sentences commuted to life imprisonment .
</item 4>

<item 5>
Capital punishment in Australia
New South Wales was the last Australian State to formally abolish the death penalty for all crimes . Victoria ( edit ) Old Melbourne Gaol gallows Victoria 's
first executions occurred in 1842 when two Aboriginal men , Tunnerminnerwait and Maulboyheenner , were hanged outside the site of the Melbourne Gaol for the
killing of two whalers in the Westernport district . Ronald Ryan was the last man executed at Pentridge Prison and in Australia . Ryan was hanged on 3 February
1967 after being convicted of the shooting death of a prison officer during a prison escape from Pentridge Prison , Coburg , Victoria in 1965 . Ryan was the
last of 186 executions . Victoria was also the state of the last woman executed in Australia . Jean Lee was hanged in 1951 . She was accused of being an
accomplice in the murder of 73 - year - old William ( ' Pop ' ) Kent . She , along with her accomplices were executed on 19 February 1951 .
</item 5>

<item 6>
Capital punishment in Australia
The last sentence of death in Western Australia ( indeed anywhere in Australia ) was passed in 1984 , but the female killer ( Brenda Hodge ) in question had her
sentence commuted to imprisonment for life , as was customary by this stage . Capital punishment was formally removed from the statutes of the state with the
passage of the Acts Amendment ( Abolition of Capital Punishment ) Act 1984 . South Australia ( edit ) The Adelaide Gaol was the site of forty - four hangings ,
from Joseph Stagg on 18 November 1840 to Glen Sabre Valance , murderer and rapist , on 24 November 1964 and three executions also occurred at Mount Gambier Gaol
. Two Ngarrindjeri men were controversially executed by hanging along the Coorong on 22 August 1840 , after a drumhead court - martial conducted by Police
Commissioner O'Halloran on the orders of Governor George Gawler . The men were found to be guilty of murdering the twenty - five survivors of the shipwreck
Maria a few months before .
</item 6>

<item 7>
Capital punishment in Australia
Most occasions where capital punishment is brought up in the media , it is regarding current cases of intense media coverage regarding murder , rape and in
extreme circumstances such as terrorism . On various occasions , the media and public express support for capital punishment for the most heinous of crimes
including mass murder such as in the cases of the Milat Backpacker Murders and the Bryant Port Arthur massacre , in which a total of 42 people were killed
stirring strong emotions as to whether or not to reintroduce the death penalty . A similar surge in public support for reintroduction occurred when Lindy
Chamberlain was convicted of murdering her baby Azaria in 1982 , although it was subsequently shown that she was not guilty . This miscarriage of justice has
been used as a powerful example of the risks of the death penalty . However , no person of significant stature or influence has advocated the death penalty for
quite some time since the last execution in 1967 . The death penalty was completely abolished in Australia with the Crimes Legislation Amendment ( Torture
Prohibition and Death Penalty Abolition ) Bill 2009 passing the Australian Senate without amendments in March 2010 .
</item 7>

<item 8>
Capital punishment in Australia
The last death sentence was given in August 1984 , when Brenda Hodge was sentenced to death by Western Australia ( and subsequently had her sentence commuted to
life imprisonment ) . Contents ( hide ) 1 History 1.1 Commonwealth 1.2 New South Wales 1.3 Victoria 1.4 Queensland 1.5 Western Australia 1.6 South Australia 1.7
Tasmania 1.8 Australian Capital Territory 1.9 Northern Territory 2 Public opinion 3 References 4 External links History ( edit ) Death sentences were carried
out under Aboriginal customary law , either directly or through sorcery . In some cases the condemned could be denied mortuary rites . The first executions
carried out under European law in Australia took place in Western Australia in 1629 , when Dutch authorities hanged the mutineers of the Batavia . Capital
punishment had been part of the legal system of Australia since British settlement and during the 19th century , crimes that could carry a death sentence
included burglary , sheep stealing , forgery , sexual assaults , murder and manslaughter , and there is one reported case of someone being executed for `` being
illegally at large '' .
</item 8>

<item 9>
Capital punishment in Australia
During the 19th century , these crimes saw about 80 people hanged each year throughout Australia . Before and after federation , each state made its own
criminal laws and punishments . For a full list see : Main article : List of people legally executed in Australia Commonwealth ( edit ) In 1973 the Death
Penalty Abolition Act 1973 of the Commonwealth abolished the death penalty for federal offences . It provided in Section 3 that the Act applied to any offence
against a law of the Commonwealth , the Territories or under an Imperial Act , and in s . 4 that `` ( a ) person is not liable to the punishment of death for
any offence '' . No executions were carried out under the bridge of the federal government and the passage of the Death Penalty Abolition Act 1973 saw the death
penalty replaced with life imprisonment as their maximum punishment . Since the Commonwealth effects of utilising this Act no more individuals have been exposed
to the death penalty and it is now replaced with life imprisonment . On 11 March 2010 Federal Parliament passed laws that prevent the death penalty from being
reintroduced by any state or territory in Australia .
</item 9>

<item 10>
Capital punishment in Australia
Jump up ^ Helen MacDonald ( 2005 ) . Human remains : Dissection and Its Histories . Yale University Press . ISBN 978 - 0 - 300 - 11699 - 1 . Jump up ^ `` Two
executed '' . Northern Standard . Darwin , NT. 8 August 1952 . p. 1 . Retrieved 3 December 2017 . Jump up ^ Williams , George ( 2 March 2010 ) . `` No death
penalty , no shades of grey '' . Sydney Morning Herald . Retrieved 3 December 2017 . Jump up ^ Australians expect Bali bomber executions , says PM By Sarah
Smiles Canberra and Mark Forbes , 13 October 2007 , Brisbane Times Jump up ^ Death penalty dead and buried as Parliament bans it for good . Herald Sun ( 2010 -
03 - 12 ) . Jump up ^ `` Australians say penalty for murder should be Imprisonment ( 64 % ) rather than the Death Penalty ( 23 % ) '' , Roy Morgan Research , 27
August 2009 . Retrieved 24 April 2017 .
</item 10>
=== END ITEM id=17adf7bf4cd3296e ===

=== ITEM id=52385031af89cb52 ===
Gold sentences and facts:
Sentence 0:  His exploits in that battle were described by Hal Moore in, "We Were Soldiers Once and Young".
  Fact 0.0: The exploits of the man referred to here in that battle were described by Hal Moore.
  Fact 0.1: Hal Moore described the exploits in the book 'We Were Soldiers Once and Young'.
Sentence 1: Harold Gregory "Hal" Moore, Jr. (February 13, 1922 – February 10, 2017) was a United States Army lieutenant general and author.
  Fact 1.0: Harold Gregory 'Hal' Moore, Jr. was born on February 13, 1922.
  Fact 1.1: Harold Gregory 'Hal' Moore, Jr. died on February 10, 2017.
  Fact 1.2: Harold Gregory 'Hal' Moore, Jr. was a United States Army lieutenant general.
  Fact 1.3: Harold Gregory 'Hal' Moore, Jr. was an author.

Retrieved items:
<item 1>
Field marshal
Field marshal (or field-marshal, abbreviated as FM) ( , ) is a very senior military rank, ordinarily senior to the general officer ranks.

 Usually it is the highest rank in an army, and when it is, few (if any) persons are appointed to it.

 It is considered as a five-star rank (OF-10) in modern-day armed forces in many countries.

 Promotion to the rank of field marshal in many countries historically required extraordinary military achievement by a general (a wartime victory).

 However, the rank has also been used as a divisional command rank and also as a brigade command rank.

 Examples of the different uses of the rank include Austria-Hungary, Prussia and Germany for an extraordinary achievement; Spain and Mexico for a divisional
command (Spanish: "mariscal de campo" ); and France, Portugal and Brazil for a brigade command (French: "maréchal de camp" , Portuguese: "marechal de campo" ).
</item 1>

<item 2>
William K. MacNulty
William Kirk MacNulty (May 22, 1892 - August 3, 1964) was a U. S. Marine with a long and distinguished record.

 He was a young U.S. Marine Corps Second Lieutenant during World War One and saw action at the Battle of the Argonne Forest.

 He served as a captain during the Second U.S. Nicaraguan Campaign (1926–33).

 During the Second World War as Lieutenant Colonel he commanded the U.S. Marine Corps defense of Guam against overwhelming Imperial Japanese forces during the
First Battle of Guam.

 He was incarcerated by the Japanese as a prisoners of war.

 He was promoted to Brigadier General during captivity and retired from military service in 1946.

 He is buried at the Golden Gate National Cemetery in San Bruno, San Mateo County, California.
</item 2>

<item 3>
Dwight D. Eisenhower
Dwight David "Ike" Eisenhower ( ; October 14, 1890 – March 28, 1969) was an American politician and Army general who served as the 34th President of the United
States from 1953 until 1961.

 During World War II, he was a five-star general in the United States Army and served as Supreme Commander of the Allied Expeditionary Forces in Europe.

 He was responsible for planning and supervising the invasion of North Africa in Operation Torch in 1942–43 and the successful invasion of France and Germany in
1944–45 from the Western Front.
</item 3>

<item 4>
Wayne W. Lambert
Wayne W. Lambert (born 1936) was an Air force Brigadier General (United States).

 He attended the United States Military Academy at West Point, New York, after already having served a year in the US Army.

 Lambert graduated from the Academy in 1959 and was commissioned a 2nd Lieutenant in the USAF that same year.

 He trained as a bomber pilot, receiving his Aviator badge in 1960.

 He has logged over 5,800 flying hours with the US Air Force.

 A seasoned combat veteran, Lambert flew over 225 combat missions in South East Asia as a B-52 crew member.

 He was awarded the Distinguished Flying Cross (United States) and received 10 awards of the Air Medal for his service during the Vietnamese War.

 After serving in a succession of lesser command positions, Lambert was promoted to the rank of Brigadier General in 1983, assuming command of the former
Strategic Air Command’s 7th Air Division, headquartered then at Ramstein Air Base in West Germany, and overseeing SAC operations throughout the European
theater.

 The Brigadier General retired from the US Air Force in 1989.
</item 4>

<item 5>
Julia Compton Moore
Julia Compton Moore (February 10, 1929April 18, 2004) was the wife of Lieutenant General (Ret.)

 Hal Moore, a United States Army officer.

 Her efforts and complaints in the aftermath of the Battle of Ia Drang prompted the U.S. Army to set up survivor support networks and casualty notification
teams consisting of uniformed officers, which are still in use.
</item 5>

<item 6>
Arthur Power
Admiral of the Fleet Sir Arthur John Power (12 April 1889 – 28 January 1960) was a Royal Navy officer.

 He took part in the First World War as a gunnery officer and saw action in the Dardanelles Campaign.

 During the inter-war years he commanded the gunnery school at HMS "Excellent" and then the aircraft carrier HMS "Ark Royal" .

 During the Second World War he played a leading role in the planning for the Allied invasion of Sicily and for the Allied invasion of Italy and then commanded
the naval forces for the actual landing of V Corps at Taranto in Italy in September 1943.

 He went on to be Commander-in-Chief of the East Indies Fleet in the closing stages of the war and conducted naval strikes on the Imperial Japanese Army in
Borneo and Malaya.

 After the War he became Second Sea Lord and Chief of Naval Personnel, Commander-in-Chief, Mediterranean Fleet and then Commander-in-Chief, Portsmouth.
</item 6>

<item 7>
Andrew Davis Bruce
Lieutenant General Andrew Davis Bruce (September 14, 1894 – July 28, 1969) was an American academic and soldier who served as the third president of the
University of Houston.

 He retired from the United States Army in 1954 as a lieutenant general after seeing action in both World War I and World War II and founding Fort Hood, Texas.

 Three countries, France, the Philippines, and the United States, awarded him service medals, including the Distinguished Service Cross, the U.S. Army's second
highest military decoration.

 Bruce is interred in Arlington National Cemetery.
</item 7>

<item 8>
Ralph P. Cousins
Ralph Pittman Cousins was an officer in the U.S. Army from 1915 to 1946.

 Born in Mexia, Texas in 1891, he graduated from the United States Military Academy in 1915.

 He served in the Cavalry before transferring to the Air Corps.

 He served in a variety of command position in the newly created air service of the U.S. Army and was instrumental in designing the model for what would become
the commercial aviation system.

 His highest grade was a major general.

 Schools under his command trained many of the aircrews who served in all theaters of World War II.

 After retiring from the Army, he became a businessman.

 Cousins died in 1964.

 He was memorialized as an air pioneer who helped bring American air power from it beginnings to its power in World War II.
</item 8>

<item 9>
Richard E. Cavazos
Richard Edward Cavazos (born January 31, 1929), a Korean War recipient of the Distinguished Service Cross as a first lieutenant, who advanced in rank to become
the United States Army's first Hispanic four-star general.

 During the Vietnam War, as a lieutenant colonel, Cavazos was awarded a second Distinguished Service Cross.

 In 1976, Cavazos became the first Mexican American to reach the rank of brigadier general in the U.S. Army.

 Cavazos served with great distinction for thirty-three years, with his final command as head of the U.S. Army Forces Command.
</item 9>

<item 10>
Nelson DeMille
Nelson Richard DeMille (born August 23, 1943) is an American author of action adventure and suspense novels.

 His novels include "Plum Island", "The Charm School", and "The Gold Coast".

 DeMille has also written under the pen names Jack Cannon, Kurt Ladner, Ellen Kay and Brad Matthews.
</item 10>

<item 11>
Algernon Willis
Admiral of the Fleet Sir Algernon Usborne Willis (17 May 1889 – 12 April 1976) was a Royal Navy officer.

 He served in the First World War and saw action at the Battle of Jutland in May 1916.

 He also served in the Second World War as Commander-in-Chief, South Atlantic in which capacity he led actions against German and Japanese raiding ships.

 He continued his war service as Flag Officer commanding 3rd Battle Squadron and Second in command of the Eastern Fleet and then as Flag Officer commanding
Force H, the force which covered North African Operations, the Allied invasion of Sicily in July 1943 and then the Allied invasion of Italy in September 1943.

 He spent the final years of the war as Commander-in-Chief, Levant, in which capacity he conducted naval operations in support of the Dodecanese Campaign, and
then as Second Sea Lord, in which capacity he arranged the manpower for the campaign in the Pacific Ocean against the Imperial Japanese Navy.

 After the war he served as Commander-in-Chief, Mediterranean Fleet, in which role he was faced with unrest in Mandatory Palestine, before he became
Commander-in-Chief, Portsmouth.
</item 11>

<item 12>
Michael Herr
Michael David Herr (April 13, 1940 – June 23, 2016) was an American writer and war correspondent, known as the author of "Dispatches" (1977), a memoir of his
time as a correspondent for "Esquire magazine" (1967–1969) during the Vietnam War.

 The book was called the best "to have been written about the Vietnam War" by "The New York Times Book Review"; novelist John le Carré called it "the best book
I have ever read on men and war in our time."

 Herr later was credited with pioneering the literary genre of the nonfiction novel, along with authors such as Truman Capote, Norman Mailer, and Tom Wolfe.
</item 12>

<item 13>
Hal Moore
Harold Gregory "Hal" Moore, Jr. (February 13, 1922 – February 10, 2017) was a United States Army lieutenant general and author.

 He was a recipient of the Distinguished Service Cross, which is the U.S. military's second highest decoration for valor, and was the first of his West Point
class (1945) to be promoted to brigadier general, major general, and lieutenant general.
</item 13>

<item 14>
George McMillin
George Johnson McMillin (November 25, 1889 – August 29, 1983 ) was a United States Navy Rear Admiral who served as the 38th and final Naval Governor of Guam.

 He graduated from the United States Naval Academy in 1911 and served as an officer during four separate conflicts: World War I, the occupation of the Dominican
Republic, the United States occupation of Veracruz, and World War II.

 He served on the staff of both the Naval Academy and the Naval War College as well.

 He is most remembered as the commander who surrendered Guamanian forces to a much larger Japanese force during the First Battle of Guam, only the second battle
of World War II involving the United States.

 He had previously evacuated all but one civilian American citizen from the island and attempted to rebuild defenses after a strong typhoon devastated the
island the year before.

 On December 8, 1941, Japanese forces invaded Guam and McMillin surrendered two days later.

 He spent the rest of the war at various Japanese prisoner of war camps.
</item 14>

<item 15>
Dispatches (book)
Dispatches is a New Journalism book by Michael Herr that describes the author's experiences in Vietnam as a war correspondent for "Esquire" magazine.

 First published in 1977, "Dispatches" was one of the first pieces of American literature that portrayed the experiences of soldiers in the Vietnam War for
American readers.
</item 15>

<item 16>
Matthew Ridgway
General Matthew Bunker Ridgway (March 3, 1895 – July 26, 1993) was the 19 Chief of Staff of the United States Army.

 He served with great distinction during World War II, where he was the Commanding General (CG) of the 82nd Airborne Division, leading it in action in Sicily,
Italy and Normandy, before taking command of the newly formed XVIII Airborne Corps in August 1944, holding this post until the end of the war, commanding it in
the Battle of the Bulge, Operation Varsity and the Western Allied invasion of Germany.
</item 16>

<item 17>
Frank A. Armstrong
Frank Alton Armstrong Jr. (May 24, 1902 – August 20, 1969) was a lieutenant general of the United States Air Force.

 As a brigadier general in the United States Army Air Forces during World War II, he was the inspiration for the main character in the novel and subsequent
film, "Twelve O'Clock High."

 After the war, he held a variety of senior leadership positions prior to and following the establishment of the USAF as an independent service in 1947.

 Promoted to major general in 1950, he advanced to lieutenant general in 1956 and retired at that rank in 1962.
</item 17>

<item 18>
Kenneth Anderson (British Army officer)
General Sir Kenneth Arthur Noel Anderson, (25 December 1891 – 29 April 1959) was a senior British Army officer who saw service in both World wars.

 He is mainly remembered as the commander of the British First Army during Operation Torch, the Allied invasion of North Africa.

 He had an outwardly reserved character and did not court popularity either with his superiors or with the public.

 His American superior, General Dwight D. Eisenhower, wrote that he was "blunt, at times to the point of rudeness".

 In consequence he is less well known than many of his contemporaries.

 Richard Mead wrote that "He handled a difficult campaign more competently than his critics suggest, but competence without flair was not good enough for a top
commander in 1944".
</item 18>

<item 19>
Myron F. Diduryk
Myron F. Diduryk (July 15, 1938 to April 24, 1970) was a Ukrainian-American United States Army Major, who played a key role as an infantry company commander in
the Battle of Ia Drang, the first major battle of the Vietnam War.

 His exploits in that battle were described by Hal Moore in, "We Were Soldiers Once and Young".

 Moore said that Diduryk was, “… the finest battlefield company commander I had ever seen, bar none.”

 Diduryk was killed in action on his second tour in Vietnam.
</item 19>

<item 20>
Mark E. Mitchell
Mark E. Mitchell is the current Acting Assistant Secretary of Defense for Special Operations and Low-Intensity Conflict of the United States Department of
Defense.

 A retired Colonel, Mitchell was the first member of the United States Army to be awarded the Distinguished Service Cross during the War in Afghanistan and was
the first to receive the award since the Vietnam War.

 In 2003, he received the award for his actions during the Battle of Qala-i-Jangi, which took place in late November – early December 2001.
</item 20>
=== END ITEM id=52385031af89cb52 ===

=== ITEM id=0672ec40e87f2145 ===
Gold sentences and facts:
Sentence 0: The park lies in the north - east of South Africa , in the eastern parts of Limpopo and Mpumalanga provinces . Phalaborwa , Limpopo is the only town in South Africa that borders the Kruger National Park . It is one of the largest national parks in the world , with an area of 19,485 square kilometres ( 7,523 sq mi ) . The park is approximately 360 kilometres ( 220 mi ) long , and has an average width of 65 kilometres ( 40 mi ) . At its widest point , the park is 90 kilometres ( 56 mi ) wide from east to west .
  Fact 0.0: The Kruger National Park lies in the north-east of South Africa.
  Fact 0.1: The Kruger National Park lies in the eastern parts of Limpopo and Mpumalanga provinces.
  Fact 0.2: Phalaborwa, Limpopo is the only town in South Africa that borders the Kruger National Park.
  Fact 0.3: The Kruger National Park is one of the largest national parks in the world.
  Fact 0.4: The Kruger National Park has an area of 19,485 square kilometres (7,523 sq mi).
  Fact 0.5: The Kruger National Park is approximately 360 kilometres (220 mi) long.
  Fact 0.6: The Kruger National Park has an average width of 65 kilometres (40 mi).
  Fact 0.7: At its widest point, the Kruger National Park is 90 kilometres (56 mi) wide from east to west.
Sentence 1: Kruger National Park is one of the largest game reserves in Africa . It covers an area of 19,485 square kilometres ( 7,523 sq mi ) in the provinces of Limpopo and Mpumalanga in northeastern South Africa , and extends 360 kilometres ( 220 mi ) from north to south and 65 kilometres ( 40 mi ) from east to west . The administrative headquarters are in Skukuza . Areas of the park were first protected by the government of the South African Republic in 1898 , and it became South Africa 's first national park in 1926 .
  Fact 1.0: Kruger National Park is one of the largest game reserves in Africa.
  Fact 1.1: Kruger National Park covers an area of 19,485 square kilometres (7,523 sq mi).
  Fact 1.2: Kruger National Park is in the provinces of Limpopo and Mpumalanga.
  Fact 1.3: Kruger National Park is in northeastern South Africa.
  Fact 1.4: Kruger National Park extends 360 kilometres (220 mi) from north to south.
  Fact 1.5: Kruger National Park extends 65 kilometres (40 mi) from east to west.
  Fact 1.6: The administrative headquarters of Kruger National Park are in Skukuza.
  Fact 1.7: Areas of Kruger National Park were first protected by the government of the South African Republic in 1898.
  Fact 1.8: Kruger National Park became South Africa's first national park in 1926.
Sentence 2: Kruger National reserve IUCN category II ( national park ) Burchell 's zebra in a Kruger landscape Location of the park ( red area ) in South Africa Location Limpopo and Mpumalanga provinces , South Africa Nearest city Nelspruit ( southern ) Phalaborwa ( central ) Coordinates 24 ° 0 ′ 41 '' S 31 ° 29 ′ 7 '' E ﻿ / ﻿ 24.01139 ° S 31.48528 ° E ﻿ / - 24.01139 ; 31.48528 Coordinates : 24 ° 0 ′ 41 '' S 31 ° 29 ′ 7 '' E ﻿ / ﻿ 24.01139 ° S 31.48528 ° E ﻿ / - 24.01139 ; 31.48528 Area 19,485 km ( 7,523 sq mi ) Established 31 May 1926 ( 1898 ) Visitors 1,336,981 ( in 2004 ) Governing body South African National Parks www.sanparks.org/parks/kruger/
  Fact 2.0: Kruger National Reserve is IUCN category II (national park).
  Fact 2.1: Kruger National Reserve is located in Limpopo and Mpumalanga provinces, South Africa.
  Fact 2.2: The nearest city to Kruger National Reserve is Nelspruit (southern).
  Fact 2.3: The nearest city to Kruger National Reserve is Phalaborwa (central).
  Fact 2.4: Kruger National Reserve has coordinates 24°0′41''S 31°29′7''E / 24.01139°S 31.48528°E.
  Fact 2.5: Kruger National Reserve has an area of 19,485 km (7,523 sq mi).
  Fact 2.6: The infobox lists Kruger National Reserve as established on 31 May 1926, with 1898 given in parentheses.
  Fact 2.7: Kruger National Reserve had 1,336,981 visitors in 2004.
  Fact 2.8: Kruger National Reserve is governed by South African National Parks.
  Fact 2.9: The website for Kruger National Reserve is www.sanparks.org/parks/kruger/.

Retrieved items:
<item 1>
Kruger National Park
and min . temperatures in ° F Precipitation totals in inches The climate of the Kruger National Park and Lowveld is subtropical . Summer days are humid and hot
. The rainy season is from September until May . The Kruger National Park website lists September and October as the driest periods , culminating in rains late
in October . The dry winter season is the ideal time to visit this region for various reasons . There is less chance of contracting malaria and the days are
milder . Viewing wildlife is more rewarding as the vegetation is more sparse and animals are drawn to the waterholes to drink every morning and evening . Flora
and Fauna ( edit ) Vegetation ( edit ) Plants life in the park consists of four main areas : Natural landscape for much of the Park Thorn trees and red bush -
willow veld ( edit ) This area lies between the western boundary and roughly the centre of the park south of the Olifants River .
</item 1>

<item 2>
Kruger National Park
Kruger National Park - Wikipedia Kruger National Park Jump to : navigation , search Kruger National reserve IUCN category II ( national park ) Burchell 's zebra
in a Kruger landscape Location of the park ( red area ) in South Africa Location Limpopo and Mpumalanga provinces , South Africa Nearest city Nelspruit (
southern ) Phalaborwa ( central ) Coordinates 24 ° 0 ′ 41 '' S 31 ° 29 ′ 7 '' E ﻿ / ﻿ 24.01139 ° S 31.48528 ° E ﻿ / - 24.01139 ; 31.48528 Coordinates : 24 ° 0 ′
41 '' S 31 ° 29 ′ 7 '' E ﻿ / ﻿ 24.01139 ° S 31.48528 ° E ﻿ / - 24.01139 ; 31.48528 Area 19,485 km ( 7,523 sq mi ) Established 31 May 1926 ( 1898 ) Visitors
1,336,981 ( in 2004 ) Governing body South African National Parks www.sanparks.
</item 2>

<item 3>
Kruger National Park
The larger communities include Bosbokrand , Acornhoek , Hazyview , Hoedspruit , Komatipoort , Malelane , Marloth Park , Nelspruit and Phalaborwa . Accommodation
and facilities ( edit ) The Kruger National Park has 21 rest camps , as well as two private lodge concessions , and 15 designated private safari lodges . The
concessions are parcels of land operated by private companies in partnership with communities , who outsource the operation of private lodges . Camping in the
park has become popular with tourists and backpackers because it is much less expensive , and open to anyone , requiring no special permission to partake . Rest
camps ( edit ) Mopani 's view over Pioneer Dam . Orpen Rest Camp . A tent in Tamboti Tented Camp . Bateleur Bushveld Camp Berg - en - Dal Camp Biyamiti Bushveld
Camp Boulders Bush Camp Balule Camp , near Olifants Camp Crocodile Bridge Camp Letaba Camp Lower Sabie Camp Malelane Camp Maroela Camp ,
</item 3>

<item 4>
Kruger National Park
The land was given back to the Makuleke people , however , they chose not to resettle on the land but to engage with the private sector to invest in tourism ,
thus resulting in the building of several game lodges . In the late 1990s , the fences between the Kruger Park and Klaserie Game Reserve , Olifants Game Reserve
and Balule Game Reserve were dropped and incorporated into the Greater Kruger Park with 40 000 hectares added to the Reserve . In 2002 , Kruger National Park ,
Gonarezhou National Park in Zimbabwe , and Limpopo National Park in Mozambique were incorporated into a peace park , the Great Limpopo Transfrontier Park .
Location and geography ( edit ) Geography of the Kruger National Park Olifants River Luvuvhu and Limpopo rivers at Crookes Corner in Pafuri triangle The park
lies in the north - east of South Africa , in the eastern parts of Limpopo and Mpumalanga provinces . Phalaborwa , Limpopo is the only town in South Africa that
borders the Kruger National Park .
</item 4>

<item 5>
Kruger National Park
Gallery ( edit ) Elephant family at an artificial water hole Male giraffes necking Two lionesses having a break after an unsuccessful hunt A greater kudu bull
See also ( edit ) South Africa portal Kruger to Canyons Biosphere Abel Chapman Battle at Kruger Great Limpopo Transfrontier Park Lower Sabie Makuleke Protected
areas of South Africa Skukuza Kruger National Park in the 1960s ( a timeline of events ) References ( edit ) Jump up ^ Rob East , ed. ( 1989 ) . `` Chapter 10 :
South Africa '' . Antelopes : Southern and South - Central Africa Pt. 2 : Global Survey and Regional Action Plans . International Union for Conservation of
Nature and Natural Resources , roughly the Size of Wales . Antelope Specialist Group . p. 60 . ISBN 978 - 2 - 88032 - 970 - 9 . Jump up ^ Merriam Webster 's
Collegiate Encyclopedia . Merriam - Webster . January 2001 . p. 902 . ISBN 978 - 0 - 87779 - 017 - 4 .
</item 5>

<item 6>
Graph query row:
park: Kruger National Park
connected_places: ['Kruger National Park', 'Limpopo', 'South Africa']
relationships: ['LOCATED_IN', 'LOCATED_IN']
</item 6>

<item 7>
Kruger National Park
16500 ° E ﻿ / - 23.94556 ; 31.16500 ﻿ ( Phalaborwa Gate ) Punda Maria Gate on the R524 road from Thohoyandou 22 ° 44 ′ 18 '' S 31 ° 0 ′ 33 '' E ﻿ / ﻿ 22.73833 °
S 31.00917 ° E ﻿ / - 22.73833 ; 31.00917 ﻿ ( Punda Maria Gate ) Pafuri Gate on the R525 road from Musina 22 ° 24 ′ 1 '' S 31 ° 2 ′ 29 '' E ﻿ / ﻿ 22.40028 ° S
31.04139 ° E ﻿ / - 22.40028 ; 31.04139 ﻿ ( Pafuri Gate ) Wilderness trails ( edit ) Nine different trails are on offer in the Kruger National Park . Some are
overnight and they last several days in areas of wilderness virtually untouched by humans . There are no set trails in the wilderness areas ; a visitor walks
along paths made by animals or seeks out new routes through the bush .
</item 7>

<item 8>
Kruger National Park
During 1923 , the first large groups of tourists started visiting the Sabie Game Reserve , but only as part of the South African Railways ' popular `` Round in
Nine '' tours . The tourist trains used the Selati railway line between Komatipoort on the Mozambican border and Tzaneen in Limpopo Province . The tour included
an overnight stop at Sabie Bridge ( now Skukuza ) and a short walk , escorted by armed rangers , into the bush . It soon became a highlight of the tour and it
gave valuable support for the campaign to proclaim the Sabie Game Reserve as a national park . Kruger National Park ( 1926 -- 1946 ) ( edit ) After the
proclamation of the Kruger National Park in 1926 , the first three tourist cars entered the park in 1927 , jumping to 180 cars in 1928 and 850 cars in 1929 .
Warden James Stevenson - Hamilton retired on 30 April 1946 , after 44 years as warden of the Kruger Park and its predecessor , the Sabi Sabi Game Reserve . 1946
-- 1994 ( edit ) Plaque in the park .
</item 8>

<item 9>
Kruger National Park
1946 -- 1994 ( edit ) Plaque in the park . Now and then people do get killed , however , this is extremely rare . Stevenson - Hamilton was replaced by Colonel
J.A.B. Sandenbergh of the South African Air Force . During 1959 , work commenced to completely fence the park boundaries . Work started on the southern boundary
along the Crocodile River and in 1960 the western and northern boundaries were fenced , followed by the eastern boundary with Mozambique . The purpose of the
fence was to curb the spread of diseases , facilitate border patrolling and inhibit the movement of poachers . The Makuleke area in the northern part of the
park was forcibly taken from the Makuleke people by the government in 1969 and about 1500 of them were relocated to land to the south so that their original
tribal areas could be integrated into the greater Kruger National Park . 1994 -- present ( edit ) In 1996 the Makuleke tribe submitted a land claim for 19,842
hectares ( 198.42 km ) in the northern part of the Kruger National Park .
</item 9>

<item 10>
Kruger National Park
including black mamba , african rock pythons , and 3000 crocodiles . Amphibians and fish ( edit ) Thirty - three species of amphibians are found in the Park ,
as well as 50 fish species . A Zambesi shark , Carcharhinus leucas , also known as the bull shark , was caught at the confluence of the Limpopo and Luvuvhu
Rivers in July 1950 . Zambezi sharks tolerate fresh water and can travel far up rivers like the Limpopo . Anti-poaching measures ( edit ) Kruger is not exempt
from the threat of poaching that many other African countries have faced . Many poachers are in search of ivory from rhino and elephant tusks . The park 's
anti-poaching unit consists of 650 SANParks game rangers , assisted by the SAPS and the SANDF ( including the SAAF ) . As of 2013 , the park is equipped with
two drones borrowed from Denel and two Aérospatiale Gazelle helicopters , donated by the RAF to augment its air space presence .
</item 10>

<item 11>
Kruger National Park
Today it is against the law to farm or hunt animals in that area . James Stevenson Hamilton noted many kraals along the Sabi River and also further north beyond
the Letaba River although the north was sparsely populated compared to the south . Many of the local natives were employed by Railway companies trying to
connect Pretoria and Maputo during the end of the 19th century . The proclaimed area , called Makuleke , was returned to the Tsonga people in 1998 . Since then
the Kruger National Park has paid royalties to the Tsonga , which is collected as a tribal fee from tourists . Sabi game Reserve ( 1898 -- 1926 ) ( edit ) In
1895 , Jakob Louis van Wyk introduced in the Volksraad of the old South African Republic a motion to create the game reserve . The area proposed extended from
the Olifants River to the Sabi River in the north . That motion , introduced together with another Volksraad member by the name of R.K.
</item 11>

<item 12>
Kruger National Park
3 Red bush - willow and mopane veld 4.1. 4 Shrub mopane veld 4.2 Birds 4.3 Mammals 4.4 Reptiles 4.5 Amphibians and fish 5 Anti-poaching measures 5.1 Poachers
5.2 Rhino horn 5.3 Ivory stocks 5.4 Other 6 Accommodation and facilities 6.1 Rest camps 6.2 Designated private lodges 6.3 Bushveld camps 6.4 Restaurants 7 Gates
to the Kruger Park 8 Wilderness trails 9 Gallery 10 See also 11 References 12 External links History ( edit ) Main article : History of the Kruger National Park
Pre-reserve ( -- 1898 ) ( edit ) The area that the park covers today was part of the last wild frontier in the eastern half of Transvaal before the Second Anglo
- Boer War . Paul Kruger , President of the Republic of South Africa at the time , proclaimed the area , which was inhabited by the Tsonga people , a sanctuary
for the protection of its wildlife .
</item 12>

<item 13>
Kruger National Park
981 ( in 2004 ) Governing body South African National Parks www.sanparks.org/parks/kruger/ Kruger National Park is one of the largest game reserves in Africa .
It covers an area of 19,485 square kilometres ( 7,523 sq mi ) in the provinces of Limpopo and Mpumalanga in northeastern South Africa , and extends 360
kilometres ( 220 mi ) from north to south and 65 kilometres ( 40 mi ) from east to west . The administrative headquarters are in Skukuza . Areas of the park
were first protected by the government of the South African Republic in 1898 , and it became South Africa 's first national park in 1926 . To the west and south
of the Kruger National Park are the two South African provinces of Limpopo and Mpumalanga . In the north is Zimbabwe , and to the east is Mozambique . It is now
part of the Great Limpopo Transfrontier Park , a peace park that links Kruger National Park with the Gonarezhou National Park in Zimbabwe , and with the Limpopo
National Park in Mozambique .
</item 13>

<item 14>
Kruger National Park
That motion , introduced together with another Volksraad member by the name of R.K. Loveday , and accepted for discussion in September 1895 by a majority of one
vote , resulted in the proclamation by Paul Kruger , president of the Transvaal Republic ( South African Republic ) , on 26 March 1898 , of a `` Government
Wildlife Park . '' This park would later be known as the Sabi Game Reserve . The park was initially created to control hunting and protect the diminished number
of animals in the park . James Stevenson - Hamilton became the first warden of the reserve in 1902 . The reserve was located in the southern one - third of the
modern park . Shingwedzi Reserve , named after the Shingwedzi River and now in northern Kruger National Park , was proclaimed in 1903 . During the following
decades all the native tribes were removed from the reserve and during the 1960s the last were removed at Makuleke in the Pafuri triangle . In 1926 , Sabie Game
Reserve , the adjacent Shingwedzi Game Reserve , and farms were combined to create Kruger National Park .
</item 14>

<item 15>
Kruger National Park
It is one of the largest national parks in the world , with an area of 19,485 square kilometres ( 7,523 sq mi ) . The park is approximately 360 kilometres ( 220
mi ) long , and has an average width of 65 kilometres ( 40 mi ) . At its widest point , the park is 90 kilometres ( 56 mi ) wide from east to west . To the
north and south of the park two rivers , the Limpopo and the Crocodile respectively , act as its natural boundaries . To the east the Lebombo Mountains separate
it from Mozambique . Its western boundary runs parallel with this range , roughly 65 kilometres ( 40 mi ) distant . The park varies in altitude between 200
metres ( 660 ft ) in the east and 840 metres ( 2,760 ft ) in the south - west near Berg - en - Dal . The highest point in the park is here , a hill called
Khandzalive . Several rivers run through the park from west to east , including the Sabie , Olifants , Crocodile , Letaba , Luvuvhu and Limpopo Rivers .
</item 15>

<item 16>
Graph query row:
park: Kruger National Park
connected_places: ['Kruger National Park', 'Mpumalanga', 'South Africa']
relationships: ['LOCATED_IN', 'LOCATED_IN']
</item 16>

<item 17>
Kruger National Park
fin24.com/Companies/TravelAndLeisure/Kruger-Park-closes-as-eateries-move-in-20131216 External links ( edit ) Find more aboutKruger National Parkat Wikipedia 's
sister projects Media from Wikimedia Commons Travel guide from Wikivoyage Map all coordinates using : OpenStreetMap Google Maps Download coordinates as : KML
GPX Kruger National Park official website Webcams in the Kruger National parks of South Africa Addo Elephant Agulhas ǀAi - ǀAis / Richtersveld Augrabies
Bontebok Camdeboo Garden Route Golden Gate Highlands Karoo Kgalagadi Kruger Mapungubwe Marakele Mokala Mountain Zebra Namaqua Table Mountain Tankwa Karoo
Tsitsikamma West Coast VIAF : 151887382 ISNI : 0000 0001 2186 0681 GND : 4098727 - 9 Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Kruger_National_Park&oldid=837962811 '' Categories : IUCN Category II Protected areas established in 1926 Kruger
National Park National parks of South
</item 17>

<item 18>
Kruger National Park
The park is part of the Kruger to Canyons Biosphere an area designated by the United Nations Educational , Scientific and Cultural Organization ( UNESCO ) as an
International Man and Biosphere Reserve ( the `` Biosphere '' ) . The park has nine main gates allowing entrance to the different camps . Contents ( hide ) 1
History 1.1 Pre-Reserve ( -- 1898 ) 1.2 Sabi Game Reserve ( 1898 -- 1926 ) 1.3 Kruger National Park ( 1926 -- 1946 ) 1.4 1946 -- 1994 1.5 1994 -- present 2
Location and geography 3 Climate 4 Flora and fauna 4.1 Vegetation 4.1. 1 Thorn trees and red bush - willow veld 4.1. 2 Knob - thorn and marula veld 4.1. 3 Red
bush - willow and mopane veld 4.1.
</item 18>

<item 19>
Kruger National Park
24139 ° E ﻿ / - 25.02500 ; 31.24139 ﻿ ( Phabeni Gate ) Paul Kruger Gate on the R536 road from Hazyview 24 ° 58 ′ 53 '' S 31 ° 29 ′ 7 '' E ﻿ / ﻿ 24.98139 ° S
31.48528 ° E ﻿ / - 24.98139 ; 31.48528 ﻿ ( Paul Kruger Gate ) Orpen Gate on the R531 road from Klaserie 24 ° 28 ′ 33 '' S 31 ° 23 ′ 27 '' E ﻿ / ﻿ 24.47583 ° S
31.39083 ° E ﻿ / - 24.47583 ; 31.39083 ﻿ ( Orpen Gate ) Phalaborwa Gate on the R71 road from Phalaborwa 23 ° 56 ′ 44 '' S 31 ° 9 ′ 54 '' E ﻿ / ﻿ 23.94556 ° S
31.16500 ° E ﻿ / - 23.94556 ; 31.
</item 19>

<item 20>
Kruger National Park
South Africa 's 22,000 white and black rhinos , of which 12,000 are found in Kruger , represent some 93 % of these species ' world population . Ivory stocks (
edit ) Kruger experienced significant elephant poaching in the 1980s , which has since abated . It holds over 48 tons of ivory in storage . According to
Convention on the International Trade in Endangered Species of Wild Flora and Fauna ( CITES ) , it is allowed to sell 30 tons . Following approval by CITES , 47
metric tons of stockpiled ivory from Kruger were auctioned on 6 November 2008 . The sale fetched approximately US $6.7 million which will be used towards
increasing anti-poaching activity . The average price for the 63 lots on auction was US $142 / kg . Other ( edit ) It is foreseen that the placement of wire
traps to procure meat would eventually become the most challenging form of poaching . A scheme has been proposed to reward adjacent communities with the
proceeds of game sales in return for their cooperation in game preservation .
</item 20>
=== END ITEM id=0672ec40e87f2145 ===
