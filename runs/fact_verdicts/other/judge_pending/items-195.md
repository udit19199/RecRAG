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

=== ITEM id=96e2b03596e87586 ===
Gold sentences and facts:
Sentence 0: No . overall No. in season Title Directed by Written by Original air date U.S. viewers ( millions ) 112 `` The Savior '' Eagle Egilsson Edward Kitsis & Adam Horowitz September 25 , 2016 ( 2016 - 09 - 25 ) 3.99 In the past , Aladdin , a `` Savior '' , is taunted by Jafar over the inevitable downfall of all Saviors . In Storybrooke , refugees arrive from the Land of Untold Stories . Emma experiences tremors and visions ; an arrested Hyde helps her receive an oracle 's vision of a hooded figure killing her . Guided by Morpheus , Gold enters Belle 's dreams to lift the sleeping curse ; he tries to renew their love , but she rejects him . `` Morpheus '' reveals he is really their unborn son , and desired this outcome . Belle wakes and leaves Gold . Henry convinces Regina that Hades may have lied about Robin Hood 's soul having been destroyed . Zelena moves in with Regina but , after learning her sister blames her for Robin Hood 's death , moves out and is approached by the Evil Queen . 113 `` A Bitter Draught '' Ron Underwood Andrew Chambliss & Dana Horgan October 2 , 2016 ( 2016 - 10 - 02 ) 3.72 In the past in the Enchanted Forest , the Evil Queen offers to aid the revenge plot of Edmond Dantes , The Count of Monte Cristo , if he kills Snow and David . When he falls in love with Snow 's handmaiden , he reneges and flees with her to the Land of Untold Stories to save her from poison . In Storybrooke , the Evil Queen recruits Zelena and uses Edmond 's heart to set him against Snow and David ; Regina kills Edmond to save the others , and realizes she retains the capacity for darkness . The Evil Queen declares that the undesirable `` untold stories '' will be played out . She gives David evidence that his father 's death was not accidental . Belle lives on Hook 's ship ; in a deal with Gold , the Evil Queen will not harm her or the baby . Emma tells Archie about her visions and notes that Regina is n't present in them and could be the hooded figure . 114 `` The Other Shoe '' Steve Pearlman Jane Espenson & Jerome Schwartz October 9 , 2016 ( 2016 - 10 - 09 ) 4.11 In the past in the Enchanted Forest , Cinderella meets Prince Thomas at the ball , but flees when she believes he loves her stepsister Clorinda ; Clorinda actually plans to elope with Thomas ' footman , Jacob , but her mother , Lady Tremaine , abducts her to the Land of Untold Stories after forcing Cinderella to betray Clorinda 's location . In Storybrooke , Ashley hopes to reconcile with Clorinda . Aided by the Evil Queen , Tremaine lures Ashley into a trap for her and Jacob . Ashley protects Jacob ; Clorinda reunites with him and forgives Cinderella , while Tremaine is arrested . Emma struggles to control her magic . Whale helps Jekyll recreate his serum , while the Evil Queen and Hyde form an alliance and she releases him . Snow White wants normality , but David secretly investigates his father 's death ; Gold provides information in exchange for David delivering a message to Belle . 115 `` Strange Case '' Alrick Riley David H. Goodman & Nelson Soler October 16 , 2016 ( 2016 - 10 - 16 ) 3.53 In the past in Victorian England , Jekyll petitions the Academy of Science for membership but Dr. Lydgate rejects him . Rumplestiltskin arrives and magically perfects Jekyll 's serum ; Jekyll transforms into Hyde , who blackmails Lydgate for Jekyll 's membership . Mary is Lydgate 's daughter and Jekyll 's unrequited love ; she and Hyde fall in love . Jekyll accidentally fatally defenestrates Mary ; he frames Hyde . In Storybrooke , Gold imprisons Belle on the ship to protect her from Hyde ; but it is Jekyll who tries to kill Belle in revenge for Rumplestiltskin 's role in Mary 's death . Hook saves Belle by killing Jekyll , and Hyde dies of identical wounds ; Regina asks Emma to kill her if necessary to stop the Evil Queen . Gold warns Belle that their child will need his protection . Mary Margaret resumes teaching , and her assistant Shirin inspires her to draw on her life as Snow . Shirin is secretly Princess Jasmine , working with the Oracle to search for Aladdin . 116 5 `` Street Rats '' Norman Buckley Edward Kitsis & Adam Horowitz October 23 , 2016 ( 2016 - 10 - 23 ) 3.40 In the past in Agrabah , Aladdin seeks a magical weapon for Jasmine , to save the kingdom from Jafar ; he is the weapon and a Savior . Jafar tempts Aladdin with magical shears that can sever him from his fate as the Savior and from his resulting death . Aladdin rejects Jafar and saves Jasmine . In Storybrooke , the Oracle is murdered . Emma helps Jasmine , hoping Aladdin 's survival ensures her own . Having faked his death , Aladdin reveals himself to Emma and confesses that he doomed Agrabah by using the shears , which he gives to her ; she asks Hook to dispose of them , but he secretly keeps them . The Evil Queen impersonates Archie to learn of Emma 's visions , and convinces Zelena to turn Archie back into a cricket . 117 6 `` Dark Waters '' Robert Duncan Andrew Chambliss & Brigitte Hales October 30 , 2016 ( 2016 - 10 - 30 ) 3.06 During the Dark Curse , Captain Nemo abducts Hook and invites him to join the crew `` family '' of his submarine , Nautilus , in their quest for the `` Mysterious Island '' , which is the Land of Untold Stories . Hook discovers the first mate is his half - brother , Liam , and decides to leave to avoid confrontation ; but Liam attacks him , instead mortally wounding Nemo , who steps in . In the present , Archie is freed . Henry confronts Hook over lying about the shears , and Liam imprisons them on Nautilus . Hook opens up and Henry accepts him as family ; they save each other and dispose of the shears . Modern medicine saves Nemo ; he , Liam , and Hook make amends . Emma and Aladdin discuss being a Savior . Jasmine reveals that Agrabah vanished . Snow supports Belle at her ultrasound . The Evil Queen seduces Gold and offers the retrieved shears in exchange for help taking Snow 's heart . 118 7 `` Heartless '' Ralph Hemecker Jane Espenson November 6 , 2016 ( 2016 - 11 - 06 ) 3.56 In the past , fugitive Snow and shepherd David separately travel to Longbourn ; she to flee the kingdom and he to sell his struggling farm . Without ever seeing each other 's faces , David saves Snow from a bounty hunter and she repays him with money to save the farm , deciding not to flee . Their hands touch and a magical sapling is created . In the present , the Evil Queen threatens to destroy Storybrooke with River of Lost Souls water unless Mary Margaret and David hand over their hearts . They learn the sapling could stop the Queen , who destroys it just after they find it . But it has shown them their previous meeting , and they conclude that their love can endure anything ; they surrender themselves . The Queen casts a sleeping curse on their hearts ; because they share Snow 's heart , the curse affects them both ; each can wake the other but immediately succumbs to the curse , so they can never be awake together . Regina uses Gold 's relationship with the Queen to separate the latter from Zelena , who earns Gold 's enmity by exposing his schemes to Belle . 119 8 `` I 'll Be Your Mirror '' Jennifer Lynch Jerome Schwartz & Leah Fong November 13 , 2016 ( 2016 - 11 - 13 ) 3.40 Regina and Emma try to magically trap the Evil Queen in the World Behind the Mirror , but she traps them there , where the Dragon is already imprisoned . Henry prepares for a date with Violet ; the Queen impersonates Regina and tries to manipulate him but he recognizes her . Emma and Regina discover Sidney was building a mirror portal out of the world and try and finish it , but the Evil Queen forces the Dragon to attack Emma and Regina , using his heart , and tries to make Henry kill the Dragon with the Hammer of Hephaestus ; he instead uses it to free his mothers . Mary Margaret and David adjust to living in shifts . Belle asks Zelena to help her escape Storybrooke via magical portal , and they form an alliance with Aladdin and Jasmine . Aladdin steals the Genie 's lamp and the Sorcerer 's wand from Gold 's shop , but Gold takes the wand back from Zelena and puts a magical tracking device on Belle . He asks the Queen to kill Zelena , as the connection between his and Zelena 's hearts protects her from him . 120 9 `` Changelings '' Mairzee Almas David H. Goodman & Brian Ridings November 27 , 2016 ( 2016 - 11 - 27 ) 3.28 In the Enchanted Forest , while served by Belle , Rumplestiltskin abducts a baby to use as bait for the Black Fairy , the mother who abandoned him ; she escapes without answering his questions . In the present , Belle receives advice from her unborn child while Gold becomes increasingly unhinged . Resenting Gold 's order to attack Zelena , the Evil Queen accelerates Belle 's pregnancy ; Mother Superior delivers Belle 's son , Gideon , and sends him into hiding ; Gold vows to find him . As the Genie has been freed , Aladdin takes his place . Zelena and Regina continue to feud . Emma obtains the sword from her vision . 121 10 `` Wish You Were Here '' Ron Underwood Edward Kitsis & Adam Horowitz December 4 , 2016 ( 2016 - 12 - 04 ) 3.27 The Black Fairy abducts Gideon . Emma discovers the sword can kill the Evil Queen without hurting Regina . The Queen steals the lamp and wishes Emma to an alternate reality where she was never the Savior ; Regina follows her . David and his allies take the lamp from the Queen , who is turned into a serpent by the hooded figure , revealed to be the adult Gideon . Jasmine wishes herself and Aladdin to Agrabah . In the `` wish realm '' , Emma lives as a princess until Regina traumatically restores her memory . Regina frees Rumplestiltskin in exchange for a magic bean , but the portal to Storybrooke closes while Regina is distracted by the appearance of Robin Hood . 122 11 `` Tougher Than the Rest '' Billy Gierhart Edward Kitsis & Adam Horowitz March 5 , 2017 ( 2017 - 03 - 05 ) 3.03 In 1990 Minnesota , a young Emma is told by a teenager that she has the power to change her fate . In present day , after they miss their way out of the Wish realm , Emma and Regina find another option for escape when they come across August , who agrees to help create a new portal . Regina goes to find Robin Hood to see if he would 've been better off without her . After Regina finds Robin , they 're caught by the Sheriff of Nottingham and later by the Wish realm Rumple . Robin believes Regina when she tells him about their being in an alternate reality . Emma discovers that August was the teenager she met back in Minnesota and inspires him to complete the portal . Emma , Regina , and Robin return to Storybrooke , where Gideon explains to Gold and Belle his intention to kill Emma so that he can acquire her savior powers and kill the Black Fairy , a move that has David furious and Belle concerned . Emma and Gideon finally meet for the battle , but Emma survives , choosing her own fate . Gideon retreats , proclaiming this far from over . Gold and Belle decide to work together for the good of their son . 123 12 `` Murder Most Foul '' Morgan Beggs Jerome Schwartz & Jane Espenson March 12 , 2017 ( 2017 - 03 - 12 ) 3.06 The events of how Robert , the father of David and James , was murdered are detailed in a flashback , in which Robert learns what happened to James after he ran away from King George . With help from Rumple , he tracks him to Pleasure Island , but their reunion is cut short by King George , who orders Robert 's execution . His death affects David in the present day after he sees visions of Robert and asks Hook to help him , despite his being reformed . When Hook becomes concerned that David is taking this investigation too far by going after Albert , he intervenes and brings David back to sanity . Hook is also worried about whether David will give him his blessing to marry Emma , but David does . Meanwhile , Regina tries to get the Wish Realm Robin assimilated into Storybrooke , but soon questions why he agreed to follow her , as it turns out that he had something else planned after he steals a chest from the vault . The truth as to who really murdered Robert is revealed when August gives Hook missing pages he took from Henry 's book . When Hook sees an illustration of David 's dad , he recognizes him and recalls murdering him during a robbery in the Enchanted Forest so that there was no witness to his crime . 124 13 `` Ill - Boding Patterns '' Ron Underwood Andrew Chambliss & Dana Horgan March 19 , 2017 ( 2017 - 03 - 19 ) 2.71 During the First Ogres War , Beowulf leads a fearsome charge on the battlefield in the Enchanted Forest of old . After every last soldier had been slain , Beowulf surrenders to death just as Rumplestiltskin intervenes , killing all the ogres . Hailed as a hero in the village , Beowulf is irked by Rumple 's new title . He creates a ruse to lead Rumple to his demise . Fearing he would not be able to follow through on protecting the villagers without Dark Magic , Rumple bestows his dagger upon Baelfire as an insurance policy . Following a turbulent exchange and threat to frame Rumplestiltskin as a murderer , Beowulf retreats . Feeling the pressure of his threat , Bae commands his father to kill him . Rumple later doses Bae with a memory potion to erase the ordeal from his mind and restore his innocence . In Storybrooke , Rumple recognizes a familiar pattern in Gideon , who makes strides in his quest to kill Emma Swan at the cost of The Blue Fairy 's vitality . Hook worries about the repercussions of telling Emma his newly unveiled secret . Meanwhile , Emma unknowingly forces a proposal after happening upon Hook 's engagement ring . Robin of Locksley attempts to flee the town , but to no avail . The Evil Queen escapes her reptilian confinement and indoctrinates Robin . 125 14 `` Page 23 '' Kate Woods David H. Goodman & Brigitte Hales March 26 , 2017 ( 2017 - 03 - 26 ) 2.85 In the Enchanted Forest , The Evil Queen is in search of a spell that will help her end Snow White for good , but her father has love in mind for his daughter and leads her on a quest to Cupid 's Arrow . However , The Evil Queen rebrands the arrow to follow hatred and discovers that the person she despises the most is herself . In Storybrooke , The Evil Queen and Regina face off in a final confrontation . Just when Regina wins the upper hand , she remembers the Evil Queen 's self - loating and evenly splits the light and the darkness in their hearts , to share their love and hate and allow the Evil Queen to reform . After Emma calls off the engagement , Hook decides to board the Nautilus with Captain Nemo . Hook later changes his mind following a conversation with Snow but , before he can return , Gideon hijacks the vessel and sends it out of Storybrooke . 126 15 `` A Wondrous Place '' Steve Pearlman Jane Espenson & Jerome Schwartz April 2 , 2017 ( 2017 - 04 - 02 ) 2.80 At a loss for hope , Regina suggests a `` girls ' night out '' for Emma with her and Snow . While at the bar , she confides in the mixologist and sheds a tear . Meanwhile , the Nautilus is transported to the Enchanted Forest , where Aladdin and Jasmine board . They have yet to locate Agrabah and are growing weary . After Hook and Jasmine confide in one another , the vessel is irrevocably damaged and Jasmine uses a genie wish to relocate the group to the island where Jafar is located . They discover a cabana belonging to Ariel and Prince Eric . Ariel has collected a genie lamp that houses Jafar . Jasmine is able to sway him into divulging the location of the hidden Agrabah before defeating him with magic dust . Through true love 's kiss , Aladdin and Jasmine , along with Hook and Ariel , are transported to the restored city and Aladdin 's genie curse is broken . Ariel supplies Hook with a means to reach Emma . Emma receives the message and Gideon , no longer masquerading as the mixologist , threatens that he will use her tears to keep Hook from returning to Storybrooke unless she helps him kill the Black Fairy . Flashbacks to Ariel and Jasmine 's first meeting show the princess falter under Jafar 's trickery . 127 16 `` Mother 's Little Helper '' Billy Gierhart Story by : Edward Kitsis & Adam Horowitz Teleplay by : Paul Karp April 9 , 2017 ( 2017 - 04 - 09 ) 2.60 In Storybrooke , Gold reveals to Emma and Snow that the Black Fairy is his mother and that the Dark Curse Regina cast was created by the Black Fairy . Emma agrees to help Gideon kill the Black Fairy , but is double - crossed by Gideon and left to die at the hands of a giant spider . Gideon opens a portal with the sword , allowing the Black Fairy to slip through into Storybrooke . Meanwhile in the Enchanted Forest , Hook wagers the Jolly Roger for a magic bean in a game of cards with Blackbeard . As Blackbeard and Hook go through the portal , it malfunctions thanks to Gideon and the duo ends up in Neverland , on the run from the remnants of Peter Pan 's Lost Boys . Back in Storybrooke , Henry experiences a disorienting shift in his Author powers , so he and Regina seek help from the only person who can aid them : the previous Author , Isaac . Isaac reveals to Regina and Henry that they are nearing the end of the story in which the savior must fight the Final Battle . Flashbacks reveal the abuses the Black Fairy inflicted on Gideon and that the Black Fairy ripped out Gideon 's heart and is controlling him to kill Emma . 128 17 `` Awake '' Sharat Raju Andrew Chambliss & Leah Fong April 16 , 2017 ( 2017 - 04 - 16 ) 2.51 Regina works feverishly to wake Snow and Charming from the Sleeping Curse . Gold comes face to face with the Black Fairy , the powerful enemy Emma must fight in the Final Battle . Hook , still in Neverland , meets up with Tiger Lily , who gives him a piece of an ancient fairy wand to aid Emma in defeating the Black Fairy . Gold confronts the Black Fairy over her manipulating Gideon with his heart and she maintains that Storybrooke would be destroyed if the two of them fought . A pixie flower allows Emma to open a doorway to Neverland and rescue Hook , who then re-proposes properly . The townsfolk gather around Emma 's sleeping parents and each take small amounts of the Sleeping Curse unto themselves , diluting it and allowing Snow and David to finally reunite . In 1993 , a pixie flower awakens Snow and Charming from their cursed selves , but an awakened Rumplestiltskin tells them they must make a difficult decision to ensure that Emma fulfills her destiny as the Savior . 129 18 `` Where Bluebirds Fly '' Michael Schultz David H. Goodman & Brigitte Hales April 23 , 2017 ( 2017 - 04 - 23 ) 2.69 In Zelena 's past , her childhood friend Stanum asks for her help in finding the Crimson Heart , a magical artifact that would be able to restore his human form after having been cursed by the Wicked Witch of the North to slowly turn into tin . Zelena 's refusal to give up her magic leads to her betraying Stanum , as she keeps the Heart and leaves him to become the Tin Man . In the Present , The Black Fairy tempts Zelena with an offer to join her , only to have Zelena oppose her instead . Regina is brought into the chaos by trying to stop her sister and they find the Black Fairy and Gideon in the crystal mines , with the Black Fairy tricking Zelena into utilizing her unstable Dark Magic to strengthen her for the Final Battle . Realizing that there is nothing left for her back in Oz , Zelena decides to help the residents fight back against the Black Fairy by using the Crimson Heart to give up her magic , thereby undoing the mess she made in the mines . Emma then uses her magic and one of the crystals to bring Mother Superior out of her coma with some help from Regina and Zelena . 130 19 `` The Black Fairy '' Alrick Riley Jerome Schwartz & Dana Horgan April 30 , 2017 ( 2017 - 04 - 30 ) 3.05 The origin of Rumplestiltskin 's true destiny is revealed , as his mother Fiona learns from the Blue Fairy and Tiger Lily that he was destined to become The Savior . When Fiona fears for her son and chooses power over protecting Rumple , it results in her becoming the Black Fairy , and the Blue Fairy banishing her to the Dark Realm . In the Present , as everyone looks for the missing wand , Gold brings Gideon and Emma into the Dream World to search for Gideon 's heart , where the events of the flashbacks unfold . Gold then confronts Fiona , but she reveals the real reason behind why he was abandoned . Gold later retrieves Gideon 's heart and tells everyone that the Black Fairy is dead , paving the way for Emma and Hook 's wedding . However , Gold and Fiona make a deal that will see the Final Battle go forward , with Emma being the Savior that will fight in it . Meanwhile , Regina helps Zelena adjust to life without her powers . 131 20 `` The Song in Your Heart '' Ron Underwood David H. Goodman & Andrew Chambliss May 7 , 2017 ( 2017 - 05 - 07 ) 2.87 In the past , Snow makes a wish that grants the entire Enchanted Forest the ability to use the gift of song as a strength , which also spreads to Oz as well . When Regina becomes affected by the wish , she finds a way to end it before the first curse takes place , but the Blue Fairy , who granted Snow the wish , tells Snow and David that the wish will be part of Emma 's destiny . In Emma 's past , her chance to make use of her talent is held back by being told she 'll be alone . This would come back to taunt Emma in the present day , as Fiona returns to use that weakness to take Emma 's heart before unleashing a new curse on her wedding day , with help from Gold by freezing her family . When Henry discovers the page in the book that reveals the song in Emma 's heart will make her stronger , not only does it embolden Emma , it stops Fiona from crushing her heart , but Fiona still tells Emma that the battle will continue . On her wedding day , Emma and Hook finally marry , just in time for the dark clouds of the Black Fairy 's curse to erupt from the clock tower and engulf them at 6 : 00 PM , setting up the final battle . 132 133 21 22 `` The Final Battle '' Steve Pearlman Ralph Hemecker Edward Kitsis & Adam Horowitz May 14 , 2017 ( 2017 - 05 - 14 ) 2.95 Fiona 's curse alters Storybrooke , institutionalizing Emma and leaving only Henry and Gold `` awake , '' while sending Emma 's other allies to their home realms . The Final Battle begins over Emma 's belief ; if she stops believing in the realms of story , they will be consumed by the Darkness and cease to exist . If all the realms are destroyed , Fiona would gain unchecked powers and be able to break the Laws of Magic at will . In the Enchanted Forest , the banished characters gather at Regina 's castle ; David and Hook obtain a magic bean and the Evil Queen sacrifices herself , holding off the Darkness to delay the group 's destruction . Fiona convinces Emma to destroy the book , but Henry hand - draws one that restores her belief in time to save everyone in the castle . Gold kills Fiona , who had hidden Belle and turned her into a coward ; this breaks the Curse , which restores everyone 's memories and reunites them in Storybrooke . However , Gideon is still under orders to kill Emma . Gold attempts to free Gideon 's heart ; however , a spell cast by the Black Fairy prevents him from doing so . Emma lays down her sword , allowing Gideon to impale her ; this releases Emma 's light magic and ends the battle . With both Gold and Emma having chosen good , Gideon is returned to infancy and the realms are restored , and those who died in the crisis are revived . The characters embark on their `` happy beginnings . '' Many years later in the New Enchanted Forest , an adult Henry vanishes while defending his daughter Lucy from an unidentified entity . Guided by Tiger Lily , Lucy travels to Seattle , where Henry no longer remembers her .
  Fact 0.0: Episode 112, 'The Savior', was directed by Eagle Egilsson and written by Edward Kitsis and Adam Horowitz.
  Fact 0.1: Episode 112 aired on September 25, 2016 and had 3.99 million U.S. viewers.
  Fact 0.2: In the past, Aladdin, a 'Savior', is taunted by Jafar over the inevitable downfall of all Saviors.
  Fact 0.3: In Storybrooke, refugees arrive from the Land of Untold Stories.
  Fact 0.4: Emma experiences tremors and visions.
  Fact 0.5: An arrested Hyde helps Emma receive an oracle's vision of a hooded figure killing her.
  Fact 0.6: Guided by Morpheus, Gold enters Belle's dreams to lift the sleeping curse.
  Fact 0.7: Gold tries to renew his love with Belle, but she rejects him.
  Fact 0.8: 'Morpheus' reveals he is really Belle and Gold's unborn son, and that he desired this outcome.
  Fact 0.9: Belle wakes and leaves Gold.
  Fact 0.10: Henry convinces Regina that Hades may have lied about Robin Hood's soul having been destroyed.
  Fact 0.11: Zelena moves in with Regina.
  Fact 0.12: After learning her sister Regina blames her for Robin Hood's death, Zelena moves out.
  Fact 0.13: Zelena is approached by the Evil Queen after moving out.
  Fact 0.14: Episode 113, 'A Bitter Draught', was directed by Ron Underwood and written by Andrew Chambliss and Dana Horgan.
  Fact 0.15: Episode 113 aired on October 2, 2016 and had 3.72 million U.S. viewers.
  Fact 0.16: In the past in the Enchanted Forest, the Evil Queen offers to aid the revenge plot of Edmond Dantes, The Count of Monte Cristo.
  Fact 0.17: The Evil Queen's offer to Edmond Dantes is conditional on him killing Snow and David.
  Fact 0.18: Edmond Dantes falls in love with Snow's handmaiden.
  Fact 0.19: Edmond Dantes reneges on the revenge plot and flees with the handmaiden to the Land of Untold Stories to save her from poison.
  Fact 0.20: In Storybrooke, the Evil Queen recruits Zelena.
  Fact 0.21: In Storybrooke, the Evil Queen uses Edmond's heart to set him against Snow and David.
  Fact 0.22: Regina kills Edmond to save the others.
  Fact 0.23: Regina realizes she retains the capacity for darkness.
  Fact 0.24: The Evil Queen declares that the undesirable 'untold stories' will be played out.
  Fact 0.25: The Evil Queen gives David evidence that his father's death was not accidental.
  Fact 0.26: Belle lives on Hook's ship.
  Fact 0.27: In a deal with Gold, the Evil Queen will not harm Belle or the baby.
  Fact 0.28: Emma tells Archie about her visions.
  Fact 0.29: Emma notes that Regina is not present in her visions and could be the hooded figure.
  Fact 0.30: Episode 114, 'The Other Shoe', was directed by Steve Pearlman and written by Jane Espenson and Jerome Schwartz.
  Fact 0.31: Episode 114 aired on October 9, 2016 and had 4.11 million U.S. viewers.
  Fact 0.32: In the past in the Enchanted Forest, Cinderella meets Prince Thomas at the ball.
  Fact 0.33: Cinderella flees when she believes Thomas loves her stepsister Clorinda.
  Fact 0.34: Clorinda actually plans to elope with Thomas' footman, Jacob.
  Fact 0.35: Clorinda's mother, Lady Tremaine, abducts Clorinda to the Land of Untold Stories.
  Fact 0.36: Lady Tremaine abducts Clorinda after forcing Cinderella to betray Clorinda's location.
  Fact 0.37: In Storybrooke, Ashley hopes to reconcile with Clorinda.
  Fact 0.38: Aided by the Evil Queen, Lady Tremaine lures Ashley into a trap for her and Jacob.
  Fact 0.39: Ashley protects Jacob.
  Fact 0.40: Clorinda reunites with Jacob and forgives Cinderella.
  Fact 0.41: Lady Tremaine is arrested.
  Fact 0.42: Emma struggles to control her magic.
  Fact 0.43: Whale helps Jekyll recreate his serum.
  Fact 0.44: The Evil Queen and Hyde form an alliance, and she releases him.
  Fact 0.45: Snow White wants normality.
  Fact 0.46: David secretly investigates his father's death.
  Fact 0.47: Gold provides information in exchange for David delivering a message to Belle.
  Fact 0.48: Episode 115, 'Strange Case', was directed by Alrick Riley and written by David H. Goodman and Nelson Soler.
  Fact 0.49: Episode 115 aired on October 16, 2016 and had 3.53 million U.S. viewers.
  Fact 0.50: In the past in Victorian England, Jekyll petitions the Academy of Science for membership.
  Fact 0.51: Dr. Lydgate rejects Jekyll's petition.
  Fact 0.52: Rumplestiltskin arrives and magically perfects Jekyll's serum.
  Fact 0.53: Jekyll transforms into Hyde.
  Fact 0.54: Hyde blackmails Lydgate for Jekyll's membership.
  Fact 0.55: Mary is Lydgate's daughter and Jekyll's unrequited love.
  Fact 0.56: Mary and Hyde fall in love.
  Fact 0.57: Jekyll accidentally fatally defenestrates Mary.
  Fact 0.58: Jekyll frames Hyde for Mary's death.
  Fact 0.59: In Storybrooke, Gold imprisons Belle on the ship to protect her from Hyde.
  Fact 0.60: Jekyll tries to kill Belle in revenge for Rumplestiltskin's role in Mary's death.
  Fact 0.61: Hook saves Belle by killing Jekyll.
  Fact 0.62: Hyde dies of identical wounds.
  Fact 0.63: Regina asks Emma to kill her if necessary to stop the Evil Queen.
  Fact 0.64: Gold warns Belle that their child will need his protection.
  Fact 0.65: Mary Margaret resumes teaching.
  Fact 0.66: Mary Margaret's assistant Shirin inspires her to draw on her life as Snow.
  Fact 0.67: Shirin is secretly Princess Jasmine.
  Fact 0.68: Princess Jasmine is working with the Oracle to search for Aladdin.
  Fact 0.69: Episode 116, 'Street Rats', is season episode 5 and was directed by Norman Buckley and written by Edward Kitsis and Adam Horowitz.
  Fact 0.70: Episode 116 aired on October 23, 2016 and had 3.40 million U.S. viewers.
  Fact 0.71: In the past in Agrabah, Aladdin seeks a magical weapon for Jasmine to save the kingdom from Jafar.
  Fact 0.72: Aladdin is the weapon and a Savior.
  Fact 0.73: Jafar tempts Aladdin with magical shears that can sever him from his fate as the Savior and from his resulting death.
  Fact 0.74: Aladdin rejects Jafar and saves Jasmine.
  Fact 0.75: In Storybrooke, the Oracle is murdered.
  Fact 0.76: Emma helps Jasmine, hoping Aladdin's survival ensures her own.
  Fact 0.77: Aladdin has faked his death.
  Fact 0.78: Aladdin reveals himself to Emma.
  Fact 0.79: Aladdin confesses that he doomed Agrabah by using the shears.
  Fact 0.80: Aladdin gives the shears to Emma.
  Fact 0.81: Emma asks Hook to dispose of the shears.
  Fact 0.82: Hook secretly keeps the shears.
  Fact 0.83: The Evil Queen impersonates Archie to learn of Emma's visions.
  Fact 0.84: The Evil Queen convinces Zelena to turn Archie back into a cricket.
  Fact 0.85: Episode 117, 'Dark Waters', is season episode 6 and was directed by Robert Duncan and written by Andrew Chambliss and Brigitte Hales.
  Fact 0.86: Episode 117 aired on October 30, 2016 and had 3.06 million U.S. viewers.
  Fact 0.87: During the Dark Curse, Captain Nemo abducts Hook.
  Fact 0.88: Captain Nemo invites Hook to join the crew 'family' of his submarine, Nautilus.
  Fact 0.89: The crew is on a quest for the 'Mysterious Island', which is the Land of Untold Stories.
  Fact 0.90: Hook discovers the first mate is his half-brother, Liam.
  Fact 0.91: Hook decides to leave to avoid confrontation.
  Fact 0.92: Liam attacks Hook, instead mortally wounding Nemo, who steps in.
  Fact 0.93: In the present, Archie is freed.
  Fact 0.94: Henry confronts Hook over lying about the shears.
  Fact 0.95: Liam imprisons Henry and Hook on Nautilus.
  Fact 0.96: Hook opens up and Henry accepts him as family.
  Fact 0.97: Henry and Hook save each other and dispose of the shears.
  Fact 0.98: Modern medicine saves Nemo.
  Fact 0.99: Nemo, Liam and Hook make amends.
  Fact 0.100: Emma and Aladdin discuss being a Savior.
  Fact 0.101: Jasmine reveals that Agrabah vanished.
  Fact 0.102: Snow supports Belle at her ultrasound.
  Fact 0.103: The Evil Queen seduces Gold.
  Fact 0.104: The Evil Queen offers Gold the retrieved shears in exchange for help taking Snow's heart.
  Fact 0.105: Episode 118, 'Heartless', is season episode 7 and was directed by Ralph Hemecker and written by Jane Espenson.
  Fact 0.106: Episode 118 aired on November 6, 2016 and had 3.56 million U.S. viewers.
  Fact 0.107: In the past, fugitive Snow and shepherd David separately travel to Longbourn.
  Fact 0.108: Snow travels to Longbourn to flee the kingdom.
  Fact 0.109: David travels to Longbourn to sell his struggling farm.
  Fact 0.110: Without seeing each other's faces, David saves Snow from a bounty hunter.
  Fact 0.111: Snow repays David with money to save the farm.
  Fact 0.112: Snow decides not to flee.
  Fact 0.113: Their hands touch and a magical sapling is created.
  Fact 0.114: In the present, the Evil Queen threatens to destroy Storybrooke with River of Lost Souls water.
  Fact 0.115: The Evil Queen's threat is unless Mary Margaret and David hand over their hearts.
  Fact 0.116: Mary Margaret and David learn the sapling could stop the Queen.
  Fact 0.117: The Queen destroys the sapling just after they find it.
  Fact 0.118: The sapling showed Mary Margaret and David their previous meeting.
  Fact 0.119: Mary Margaret and David conclude that their love can endure anything.
  Fact 0.120: Mary Margaret and David surrender themselves.
  Fact 0.121: The Queen casts a sleeping curse on their hearts.
  Fact 0.122: Because they share Snow's heart, the curse affects both of them.
  Fact 0.123: Each can wake the other but immediately succumbs to the curse.
  Fact 0.124: They can never be awake together.
  Fact 0.125: Regina uses Gold's relationship with the Queen to separate the Queen from Zelena.
  Fact 0.126: Zelena earns Gold's enmity by exposing his schemes to Belle.
  Fact 0.127: Episode 119, 'I'll Be Your Mirror', is season episode 8 and was directed by Jennifer Lynch and written by Jerome Schwartz and Leah Fong.
  Fact 0.128: Episode 119 aired on November 13, 2016 and had 3.40 million U.S. viewers.
  Fact 0.129: Regina and Emma try to magically trap the Evil Queen in the World Behind the Mirror.
  Fact 0.130: The Evil Queen traps Regina and Emma in the World Behind the Mirror.
  Fact 0.131: The Dragon is already imprisoned in the World Behind the Mirror.
  Fact 0.132: Henry prepares for a date with Violet.
  Fact 0.133: The Queen impersonates Regina and tries to manipulate Henry.
  Fact 0.134: Henry recognizes the Queen.
  Fact 0.135: Emma and Regina discover Sidney was building a mirror portal out of the world.
  Fact 0.136: Emma and Regina try to finish the mirror portal.
  Fact 0.137: The Evil Queen forces the Dragon to attack Emma and Regina, using his heart.
  Fact 0.138: The Evil Queen tries to make Henry kill the Dragon with the Hammer of Hephaestus.
  Fact 0.139: Henry instead uses the Hammer of Hephaestus to free his mothers.
  Fact 0.140: Mary Margaret and David adjust to living in shifts.
  Fact 0.141: Belle asks Zelena to help her escape Storybrooke via magical portal.
  Fact 0.142: Belle and Zelena form an alliance with Aladdin and Jasmine.
  Fact 0.143: Aladdin steals the Genie's lamp and the Sorcerer's wand from Gold's shop.
  Fact 0.144: Gold takes the wand back from Zelena.
  Fact 0.145: Gold puts a magical tracking device on Belle.
  Fact 0.146: Gold asks the Queen to kill Zelena.
  Fact 0.147: The connection between Gold's and Zelena's hearts protects Zelena from Gold.
  Fact 0.148: Episode 120, 'Changelings', is season episode 9 and was directed by Mairzee Almas and written by David H. Goodman and Brian Ridings.
  Fact 0.149: Episode 120 aired on November 27, 2016 and had 3.28 million U.S. viewers.
  Fact 0.150: In the Enchanted Forest, Rumplestiltskin, while served by Belle, abducts a baby.
  Fact 0.151: Rumplestiltskin uses the abducted baby as bait for the Black Fairy, the mother who abandoned him.
  Fact 0.152: The Black Fairy escapes without answering Rumplestiltskin's questions.
  Fact 0.153: In the present, Belle receives advice from her unborn child.
  Fact 0.154: In the present, Gold becomes increasingly unhinged.
  Fact 0.155: The Evil Queen resents Gold's order to attack Zelena.
  Fact 0.156: The Evil Queen accelerates Belle's pregnancy.
  Fact 0.157: Mother Superior delivers Belle's son, Gideon.
  Fact 0.158: Mother Superior sends Gideon into hiding.
  Fact 0.159: Gold vows to find Gideon.
  Fact 0.160: The Genie has been freed.
  Fact 0.161: Aladdin takes the Genie's place.
  Fact 0.162: Zelena and Regina continue to feud.
  Fact 0.163: Emma obtains the sword from her vision.
  Fact 0.164: Episode 121, 'Wish You Were Here', is season episode 10 and was directed by Ron Underwood and written by Edward Kitsis and Adam Horowitz.
  Fact 0.165: Episode 121 aired on December 4, 2016 and had 3.27 million U.S. viewers.
  Fact 0.166: The Black Fairy abducts Gideon.
  Fact 0.167: Emma discovers the sword can kill the Evil Queen without hurting Regina.
  Fact 0.168: The Queen steals the lamp.
  Fact 0.169: The Queen wishes Emma to an alternate reality where Emma was never the Savior.
  Fact 0.170: Regina follows the Queen into the alternate reality.
  Fact 0.171: David and his allies take the lamp from the Queen.
  Fact 0.172: The Queen is turned into a serpent by the hooded figure.
  Fact 0.173: The hooded figure is revealed to be the adult Gideon.
  Fact 0.174: Jasmine wishes herself and Aladdin to Agrabah.
  Fact 0.175: In the 'wish realm', Emma lives as a princess.
  Fact 0.176: Regina traumatically restores Emma's memory in the wish realm.
  Fact 0.177: Regina frees Rumplestiltskin in exchange for a magic bean.
  Fact 0.178: The portal to Storybrooke closes while Regina is distracted by the appearance of Robin Hood.
  Fact 0.179: Episode 122, 'Tougher Than the Rest', is season episode 11 and was directed by Billy Gierhart and written by Edward Kitsis and Adam Horowitz.
  Fact 0.180: Episode 122 aired on March 5, 2017 and had 3.03 million U.S. viewers.
  Fact 0.181: In 1990 Minnesota, a young Emma is told by a teenager that she has the power to change her fate.
  Fact 0.182: In the present day, Emma and Regina miss their way out of the Wish realm.
  Fact 0.183: Emma and Regina find another option for escape when they come across August.
  Fact 0.184: August agrees to help create a new portal.
  Fact 0.185: Regina goes to find Robin Hood to see if he would have been better off without her.
  Fact 0.186: Regina and Robin are caught by the Sheriff of Nottingham.
  Fact 0.187: Regina and Robin are later caught by the Wish realm Rumple.
  Fact 0.188: Robin believes Regina when she tells him about their being in an alternate reality.
  Fact 0.189: Emma discovers that August was the teenager she met in Minnesota.
  Fact 0.190: Emma inspires August to complete the portal.
  Fact 0.191: Emma, Regina and Robin return to Storybrooke.
  Fact 0.192: Gideon explains to Gold and Belle his intention to kill Emma.
  Fact 0.193: Gideon intends to kill Emma so that he can acquire her savior powers and kill the Black Fairy.
  Fact 0.194: Gideon's intention has David furious and Belle concerned.
  Fact 0.195: Emma and Gideon finally meet for the battle.
  Fact 0.196: Emma survives, choosing her own fate.
  Fact 0.197: Gideon retreats, proclaiming this far from over.
  Fact 0.198: Gold and Belle decide to work together for the good of their son.
  Fact 0.199: Episode 123, 'Murder Most Foul', is season episode 12 and was directed by Morgan Beggs and written by Jerome Schwartz and Jane Espenson.
  Fact 0.200: Episode 123 aired on March 12, 2017 and had 3.06 million U.S. viewers.
  Fact 0.201: A flashback details how Robert, the father of David and James, was murdered.
  Fact 0.202: In the flashback, Robert learns what happened to James after James ran away from King George.
  Fact 0.203: With help from Rumple, Robert tracks James to Pleasure Island.
  Fact 0.204: King George cuts short Robert and James' reunion.
  Fact 0.205: King George orders Robert's execution.
  Fact 0.206: Robert's death affects David in the present day.
  Fact 0.207: David sees visions of Robert and asks Hook to help him, despite Hook being reformed.
  Fact 0.208: Hook becomes concerned that David is taking the investigation too far by going after Albert.
  Fact 0.209: Hook intervenes and brings David back to sanity.
  Fact 0.210: Hook is worried about whether David will give him his blessing to marry Emma.
  Fact 0.211: David gives Hook his blessing to marry Emma.
  Fact 0.212: Regina tries to get the Wish Realm Robin assimilated into Storybrooke.
  Fact 0.213: Regina questions why Robin agreed to follow her.
  Fact 0.214: Robin had something else planned, and he steals a chest from the vault.
  Fact 0.215: The truth about who murdered Robert is revealed when August gives Hook missing pages he took from Henry's book.
  Fact 0.216: Hook sees an illustration of David's dad and recognizes him.
  Fact 0.217: Hook recalls murdering David's dad during a robbery in the Enchanted Forest so that there was no witness to his crime.
  Fact 0.218: Episode 124, 'Ill-Boding Patterns', is season episode 13 and was directed by Ron Underwood and written by Andrew Chambliss and Dana Horgan.
  Fact 0.219: Episode 124 aired on March 19, 2017 and had 2.71 million U.S. viewers.
  Fact 0.220: During the First Ogres War, Beowulf leads a fearsome charge on the battlefield in the Enchanted Forest of old.
  Fact 0.221: After every last soldier had been slain, Beowulf surrenders to death just as Rumplestiltskin intervenes.
  Fact 0.222: Rumplestiltskin kills all the ogres.
  Fact 0.223: Beowulf is irked by Rumple's new title as a hero in the village.
  Fact 0.224: Beowulf creates a ruse to lead Rumple to his demise.
  Fact 0.225: Fearing he would not be able to protect the villagers without Dark Magic, Rumple bestows his dagger upon Baelfire as an insurance policy.
  Fact 0.226: Beowulf retreats after a turbulent exchange and a threat to frame Rumplestiltskin as a murderer.
  Fact 0.227: Feeling the pressure of Beowulf's threat, Bae commands his father to kill him.
  Fact 0.228: Rumple later doses Bae with a memory potion to erase the ordeal from his mind and restore his innocence.
  Fact 0.229: In Storybrooke, Rumple recognizes a familiar pattern in Gideon.
  Fact 0.230: Gideon makes strides in his quest to kill Emma Swan at the cost of the Blue Fairy's vitality.
  Fact 0.231: Hook worries about the repercussions of telling Emma his newly unveiled secret.
  Fact 0.232: Emma unknowingly forces a proposal after happening upon Hook's engagement ring.
  Fact 0.233: Robin of Locksley attempts to flee the town, but to no avail.
  Fact 0.234: The Evil Queen escapes her reptilian confinement.
  Fact 0.235: The Evil Queen indoctrinates Robin.
  Fact 0.236: Episode 125, 'Page 23', is season episode 14 and was directed by Kate Woods and written by David H. Goodman and Brigitte Hales.
  Fact 0.237: Episode 125 aired on March 26, 2017 and had 2.85 million U.S. viewers.
  Fact 0.238: In the Enchanted Forest, the Evil Queen is in search of a spell that will help her end Snow White for good.
  Fact 0.239: The Evil Queen's father has love in mind for his daughter and leads her on a quest to Cupid's Arrow.
  Fact 0.240: The Evil Queen rebrands the arrow to follow hatred.
  Fact 0.241: The Evil Queen discovers that the person she despises the most is herself.
  Fact 0.242: In Storybrooke, the Evil Queen and Regina face off in a final confrontation.
  Fact 0.243: When Regina wins the upper hand, she remembers the Evil Queen's self-loathing.
  Fact 0.244: Regina evenly splits the light and the darkness in their hearts, to share their love and hate.
  Fact 0.245: Regina's split allows the Evil Queen to reform.
  Fact 0.246: After Emma calls off the engagement, Hook decides to board the Nautilus with Captain Nemo.
  Fact 0.247: Hook later changes his mind following a conversation with Snow.
  Fact 0.248: Before Hook can return, Gideon hijacks the Nautilus.
  Fact 0.249: Gideon sends the Nautilus out of Storybrooke.
  Fact 0.250: Episode 126, 'A Wondrous Place', is season episode 15 and was directed by Steve Pearlman and written by Jane Espenson and Jerome Schwartz.
  Fact 0.251: Episode 126 aired on April 2, 2017 and had 2.80 million U.S. viewers.
  Fact 0.252: At a loss for hope, Regina suggests a 'girls' night out' for Emma with her and Snow.
  Fact 0.253: At the bar, Regina confides in the mixologist and sheds a tear.
  Fact 0.254: In the Enchanted Forest, the Nautilus is transported.
  Fact 0.255: Aladdin and Jasmine board the Nautilus.
  Fact 0.256: Aladdin and Jasmine have yet to locate Agrabah and are growing weary.
  Fact 0.257: After Hook and Jasmine confide in one another, the vessel is irrevocably damaged.
  Fact 0.258: Jasmine uses a genie wish to relocate the group to the island where Jafar is located.
  Fact 0.259: The group discovers a cabana belonging to Ariel and Prince Eric.
  Fact 0.260: Ariel has collected a genie lamp that houses Jafar.
  Fact 0.261: Jasmine sways Jafar into divulging the location of the hidden Agrabah.
  Fact 0.262: Jasmine defeats Jafar with magic dust.
  Fact 0.263: Through true love's kiss, Aladdin and Jasmine, along with Hook and Ariel, are transported to the restored city.
  Fact 0.264: Aladdin's genie curse is broken.
  Fact 0.265: Ariel supplies Hook with a means to reach Emma.
  Fact 0.266: Emma receives the message.
  Fact 0.267: Gideon, no longer masquerading as the mixologist, threatens to use Emma's tears to keep Hook from returning to Storybrooke.
  Fact 0.268: Gideon's threat is unless Emma helps him kill the Black Fairy.
  Fact 0.269: Flashbacks to Ariel and Jasmine's first meeting show the princess faltering under Jafar's trickery.
  Fact 0.270: Episode 127, 'Mother's Little Helper', is season episode 16 and was directed by Billy Gierhart, with a story by Edward Kitsis and Adam Horowitz and a teleplay by Paul Karp.
  Fact 0.271: Episode 127 aired on April 9, 2017 and had 2.60 million U.S. viewers.
  Fact 0.272: In Storybrooke, Gold reveals to Emma and Snow that the Black Fairy is his mother.
  Fact 0.273: Gold reveals to Emma and Snow that the Dark Curse Regina cast was created by the Black Fairy.
  Fact 0.274: Emma agrees to help Gideon kill the Black Fairy.
  Fact 0.275: Gideon double-crosses Emma.
  Fact 0.276: Gideon leaves Emma to die at the hands of a giant spider.
  Fact 0.277: Gideon opens a portal with the sword.
  Fact 0.278: The portal allows the Black Fairy to slip through into Storybrooke.
  Fact 0.279: In the Enchanted Forest, Hook wagers the Jolly Roger for a magic bean in a game of cards with Blackbeard.
  Fact 0.280: As Blackbeard and Hook go through the portal, it malfunctions thanks to Gideon.
  Fact 0.281: Blackbeard and Hook end up in Neverland.
  Fact 0.282: Blackbeard and Hook are on the run from the remnants of Peter Pan's Lost Boys.
  Fact 0.283: In Storybrooke, Henry experiences a disorienting shift in his Author powers.
  Fact 0.284: Henry and Regina seek help from the previous Author, Isaac.
  Fact 0.285: Isaac reveals to Regina and Henry that they are nearing the end of the story.
  Fact 0.286: In the story, the savior must fight the Final Battle.
  Fact 0.287: Flashbacks reveal the abuses the Black Fairy inflicted on Gideon.
  Fact 0.288: The Black Fairy ripped out Gideon's heart.
  Fact 0.289: The Black Fairy is controlling Gideon to kill Emma.
  Fact 0.290: Episode 128, 'Awake', is season episode 17 and was directed by Sharat Raju and written by Andrew Chambliss and Leah Fong.
  Fact 0.291: Episode 128 aired on April 16, 2017 and had 2.51 million U.S. viewers.
  Fact 0.292: Regina works feverishly to wake Snow and Charming from the Sleeping Curse.
  Fact 0.293: Gold comes face to face with the Black Fairy.
  Fact 0.294: The Black Fairy is the powerful enemy Emma must fight in the Final Battle.
  Fact 0.295: In Neverland, Hook meets up with Tiger Lily.
  Fact 0.296: Tiger Lily gives Hook a piece of an ancient fairy wand to aid Emma in defeating the Black Fairy.
  Fact 0.297: Gold confronts the Black Fairy over her manipulating Gideon with his heart.
  Fact 0.298: The Black Fairy maintains that Storybrooke would be destroyed if she and Gold fought.
  Fact 0.299: A pixie flower allows Emma to open a doorway to Neverland.
  Fact 0.300: Emma rescues Hook.
  Fact 0.301: Hook re-proposes properly.
  Fact 0.302: The townsfolk gather around Emma's sleeping parents.
  Fact 0.303: The townsfolk each take small amounts of the Sleeping Curse unto themselves, diluting it.
  Fact 0.304: Diluting the curse allows Snow and David to finally reunite.
  Fact 0.305: In 1993, a pixie flower awakens Snow and Charming from their cursed selves.
  Fact 0.306: An awakened Rumplestiltskin tells Snow and Charming they must make a difficult decision to ensure that Emma fulfills her destiny as the Savior.
  Fact 0.307: Episode 129, 'Where Bluebirds Fly', is season episode 18 and was directed by Michael Schultz and written by David H. Goodman and Brigitte Hales.
  Fact 0.308: Episode 129 aired on April 23, 2017 and had 2.69 million U.S. viewers.
  Fact 0.309: In Zelena's past, her childhood friend Stanum asks for her help in finding the Crimson Heart.
  Fact 0.310: The Crimson Heart is a magical artifact that would restore Stanum's human form.
  Fact 0.311: Stanum was cursed by the Wicked Witch of the North to slowly turn into tin.
  Fact 0.312: Zelena refuses to give up her magic.
  Fact 0.313: Zelena betrays Stanum by keeping the Heart.
  Fact 0.314: Zelena leaves Stanum to become the Tin Man.
  Fact 0.315: In the present, the Black Fairy tempts Zelena with an offer to join her.
  Fact 0.316: Zelena opposes the Black Fairy instead.
  Fact 0.317: Regina is brought into the chaos by trying to stop her sister.
  Fact 0.318: Regina and Zelena find the Black Fairy and Gideon in the crystal mines.
  Fact 0.319: The Black Fairy tricks Zelena into utilizing her unstable Dark Magic to strengthen her for the Final Battle.
  Fact 0.320: Zelena realizes there is nothing left for her back in Oz.
  Fact 0.321: Zelena decides to help the residents fight back against the Black Fairy.
  Fact 0.322: Zelena uses the Crimson Heart to give up her magic.
  Fact 0.323: Giving up her magic undoes the mess Zelena made in the mines.
  Fact 0.324: Emma uses her magic and one of the crystals to bring Mother Superior out of her coma.
  Fact 0.325: Regina and Zelena help Emma bring Mother Superior out of her coma.
  Fact 0.326: Episode 130, 'The Black Fairy', is season episode 19 and was directed by Alrick Riley and written by Jerome Schwartz and Dana Horgan.
  Fact 0.327: Episode 130 aired on April 30, 2017 and had 3.05 million U.S. viewers.
  Fact 0.328: The origin of Rumplestiltskin's true destiny is revealed.
  Fact 0.329: Rumplestiltskin's mother, Fiona, learns from the Blue Fairy and Tiger Lily that he was destined to become The Savior.
  Fact 0.330: Fiona fears for her son and chooses power over protecting Rumple.
  Fact 0.331: Fiona becomes the Black Fairy.
  Fact 0.332: The Blue Fairy banishes Fiona to the Dark Realm.
  Fact 0.333: In the present, everyone looks for the missing wand.
  Fact 0.334: Gold brings Gideon and Emma into the Dream World to search for Gideon's heart.
  Fact 0.335: The events of the flashbacks unfold in the Dream World.
  Fact 0.336: Gold confronts Fiona.
  Fact 0.337: Fiona reveals the real reason behind why Gold was abandoned.
  Fact 0.338: Gold retrieves Gideon's heart.
  Fact 0.339: Gold tells everyone that the Black Fairy is dead.
  Fact 0.340: The Black Fairy's death paves the way for Emma and Hook's wedding.
  Fact 0.341: Gold and Fiona make a deal that will see the Final Battle go forward.
  Fact 0.342: Emma will be the Savior that fights in the Final Battle.
  Fact 0.343: Regina helps Zelena adjust to life without her powers.
  Fact 0.344: Episode 131, 'The Song in Your Heart', is season episode 20 and was directed by Ron Underwood and written by David H. Goodman and Andrew Chambliss.
  Fact 0.345: Episode 131 aired on May 7, 2017 and had 2.87 million U.S. viewers.
  Fact 0.346: In the past, Snow makes a wish that grants the entire Enchanted Forest the ability to use the gift of song as a strength.
  Fact 0.347: The wish also spreads to Oz.
  Fact 0.348: Regina becomes affected by the wish.
  Fact 0.349: Regina finds a way to end the wish before the first curse takes place.
  Fact 0.350: The Blue Fairy, who granted Snow the wish, tells Snow and David that the wish will be part of Emma's destiny.
  Fact 0.351: In Emma's past, her chance to make use of her talent is held back by being told she'll be alone.
  Fact 0.352: The weakness of being told she'll be alone comes back to taunt Emma in the present day.
  Fact 0.353: Fiona returns to use that weakness to take Emma's heart.
  Fact 0.354: Fiona unleashes a new curse on Emma's wedding day, with help from Gold.
  Fact 0.355: The curse freezes Emma's family.
  Fact 0.356: Henry discovers the page in the book that reveals the song in Emma's heart will make her stronger.
  Fact 0.357: The song embolden Emma.
  Fact 0.358: The song stops Fiona from crushing Emma's heart.
  Fact 0.359: Fiona tells Emma that the battle will continue.
  Fact 0.360: On her wedding day, Emma and Hook finally marry.
  Fact 0.361: Dark clouds of the Black Fairy's curse erupt from the clock tower at 6:00 PM.
  Fact 0.362: The dark clouds engulf Emma and Hook.
  Fact 0.363: The curse sets up the final battle.
  Fact 0.364: Season episodes 21 and 22, 'The Final Battle', were directed by Steve Pearlman and Ralph Hemecker and written by Edward Kitsis and Adam Horowitz.
  Fact 0.365: The Final Battle aired on May 14, 2017 and had 2.95 million U.S. viewers.
  Fact 0.366: Fiona's curse alters Storybrooke.
  Fact 0.367: Fiona's curse institutionalizes Emma.
  Fact 0.368: Fiona's curse leaves only Henry and Gold 'awake'.
  Fact 0.369: Fiona's curse sends Emma's other allies to their home realms.
  Fact 0.370: The Final Battle begins over Emma's belief.
  Fact 0.371: If Emma stops believing in the realms of story, they will be consumed by the Darkness and cease to exist.
  Fact 0.372: If all the realms are destroyed, Fiona would gain unchecked powers.
  Fact 0.373: If all the realms are destroyed, Fiona would be able to break the Laws of Magic at will.
  Fact 0.374: In the Enchanted Forest, the banished characters gather at Regina's castle.
  Fact 0.375: David and Hook obtain a magic bean.
  Fact 0.376: The Evil Queen sacrifices herself.
  Fact 0.377: The Evil Queen holds off the Darkness to delay the group's destruction.
  Fact 0.378: Fiona convinces Emma to destroy the book.
  Fact 0.379: Henry hand-draws a new book.
  Fact 0.380: Henry's hand-drawn book restores Emma's belief in time to save everyone in the castle.
  Fact 0.381: Gold kills Fiona.
  Fact 0.382: Fiona had hidden Belle and turned her into a coward.
  Fact 0.383: Gold's killing of Fiona breaks the Curse.
  Fact 0.384: Breaking the Curse restores everyone's memories.
  Fact 0.385: Breaking the Curse reunites everyone in Storybrooke.
  Fact 0.386: Gideon is still under orders to kill Emma.
  Fact 0.387: Gold attempts to free Gideon's heart.
  Fact 0.388: A spell cast by the Black Fairy prevents Gold from freeing Gideon's heart.
  Fact 0.389: Emma lays down her sword, allowing Gideon to impale her.
  Fact 0.390: Gideon impaling Emma releases Emma's light magic and ends the battle.
  Fact 0.391: Gold and Emma have both chosen good.
  Fact 0.392: Gideon is returned to infancy.
  Fact 0.393: The realms are restored.
  Fact 0.394: Those who died in the crisis are revived.
  Fact 0.395: The characters embark on their 'happy beginnings'.
  Fact 0.396: Many years later in the New Enchanted Forest, an adult Henry vanishes while defending his daughter Lucy from an unidentified entity.
  Fact 0.397: Guided by Tiger Lily, Lucy travels to Seattle.
  Fact 0.398: In Seattle, Henry no longer remembers Lucy.

Retrieved items:
<item 1>
Once Upon a Time (season 6)
Guided by Tiger Lily , Lucy travels to Seattle , where Henry no longer remembers her . Production ( edit ) Development ( edit ) Executive producers Adam
Horowitz and Edward Kitsis announced that they were ending the half - season arc structure that was seen in seasons three through five , with Horowitz saying ,
`` We 're also planning a 22 - episode story as opposed to breaking it up into two halves this year . It has been really exciting and fun . '' Kitsis added : ``
We are changing around what we 're doing this year and going back to that season 1 mentality of small town stories and smaller arcs . '' This season will focus
on Storybrooke as the main setting , but will also show new realms and there will be the exploration of the Savior 's mythology . Kitsis and Horowitz hired two
directors from their Freeform series Dead of Summer , Norman Buckley , Mairzee Almas , and Michael Schultz helm episodes of the season . Jennifer Lynch directed
the eighth episode of the season , `` I 'll Be Your Mirror '' .
</item 1>

<item 2>
Once Upon a Time (season 6)
-- Executive producers Kitsis and Horowitz on Once 's interpretation of Aladdin . Emilie de Ravin told fans that she will be returning for the sixth season . It
was also announced later that Sam Witwer and Hank Harris have signed a contract to play two new recurring characters on the sixth season of the show . On March
29 , 2016 , Lana Parrilla confirmed she would be returning for the sixth season . Robert Carlyle was confirmed to be returning for the sixth season as
Rumplestiltskin along with Rebecca Mader as Zelena and Jared Gilmore as Henry Mills . It was announced that Giles Matthey was cast as Morpheus , who is slated
to appear in the first episode of the season . On July 20 , it was announced that Craig Horner would be portraying the Count of Monte Cristo , who was
introduced in the second episode of the season .
</item 2>

<item 3>
Once Upon a Time (season 6)
In April 2017 , Horowitz and Kitsis confirmed that a group of characters will indeed have their stories wrapped up by the end of the season in acknowledging the
potential cast changes , saying : `` We planned this finale from the beginning of the year , so whoever stays and whoever goes ... all those questions have
already been dealt with . The audience does not have to fear ( anything feeling ) incomplete . '' On May 8 , Morrison confirmed that she had declined an offer
to remain on the show and that the sixth season would be her last , signaling the end of Emma 's time on the show as the main protagonist . On May 11 , Rebecca
Mader announced that she would also be leaving the show at the end of the season , citing creative decisions beyond her control . On May 12 , season six was
announced to be the last for four additional main actors : Ginnifer Goodwin , Josh Dallas , Jared Gilmore , and Emilie de Ravin . Thus , characters seeing their
storylines wrapped up in the season six finale include Emma Swan , Snow White , Prince Charming , Belle , and Zelena .
</item 3>

<item 4>
Once Upon a Time (season 6)
119 8 `` I 'll Be Your Mirror '' Jennifer Lynch Jerome Schwartz & Leah Fong November 13 , 2016 ( 2016 - 11 - 13 ) 3.40 Regina and Emma try to magically trap the
Evil Queen in the World Behind the Mirror , but she traps them there , where the Dragon is already imprisoned . Henry prepares for a date with Violet ; the
Queen impersonates Regina and tries to manipulate him but he recognizes her . Emma and Regina discover Sidney was building a mirror portal out of the world and
try and finish it , but the Evil Queen forces the Dragon to attack Emma and Regina , using his heart , and tries to make Henry kill the Dragon with the Hammer
of Hephaestus ; he instead uses it to free his mothers . Mary Margaret and David adjust to living in shifts . Belle asks Zelena to help her escape Storybrooke
via magical portal , and they form an alliance with Aladdin and Jasmine . Aladdin steals the Genie 's lamp and the Sorcerer 's wand from Gold 's shop , but Gold
takes the wand back from Zelena and puts a magical tracking device on Belle .
</item 4>

<item 5>
Once Upon a Time (season 6)
Gold kills Fiona , who had hidden Belle and turned her into a coward ; this breaks the Curse , which restores everyone 's memories and reunites them in
Storybrooke . However , Gideon is still under orders to kill Emma . Gold attempts to free Gideon 's heart ; however , a spell cast by the Black Fairy prevents
him from doing so . Emma lays down her sword , allowing Gideon to impale her ; this releases Emma 's light magic and ends the battle . With both Gold and Emma
having chosen good , Gideon is returned to infancy and the realms are restored , and those who died in the crisis are revived . The characters embark on their
`` happy beginnings . '' Many years later in the New Enchanted Forest , an adult Henry vanishes while defending his daughter Lucy from an unidentified entity .
Guided by Tiger Lily , Lucy travels to Seattle , where Henry no longer remembers her .
</item 5>

<item 6>
Once Upon a Time (season 6)
Contents ( hide ) 1 Premise 2 Cast and characters 2.1 Regular 2.2 Recurring 2.3 Guest 3 Episodes 4 Production 4.1 Development 4.1. 1 Musical episode 4.2 Casting
5 Ratings 6 References 7 External links Premise ( edit ) The residents of Storybrooke are faced with threats from the Evil Queen and Mr. Hyde , both with
different agendas following the arrival of refugees from the Land of Untold Stories . This leads to events to test Emma 's savior abilities that results in the
arrival of the Black Fairy to begin the Final Battle that was prophesied centuries ago . As dark and light collides , a new , and darker curse is unleashed ,
leading to the fall of all the realms with magic . The Final Battle is fought and won , leading to the heroes earning their happy beginnings , but a new
adventure begins in the far future for an adult Henry involving his daughter Lucy , and another curse looming across the New Enchanted Forest inhabitants .
</item 6>

<item 7>
Once Upon a Time (season 6)
Once Upon a Time ( season 6 ) - wikipedia Once Upon a Time ( season 6 ) Jump to : navigation , search Once Upon a Time ( season 6 ) DVD cover Starring Ginnifer
Goodwin Jennifer Morrison Lana Parrilla Josh Dallas Emilie de Ravin Colin O'Donoghue Jared S. Gilmore Rebecca Mader Robert Carlyle Country of origin United
States No. of episodes 22 Release Original network ABC Original release September 25 , 2016 ( 2016 - 09 - 25 ) -- May 14 , 2017 ( 2017 - 05 - 14 ) Season
chronology ← Previous Season 5 Next → Season 7 List of Once Upon a Time episodes The sixth season of the American ABC fantasy - drama Once Upon a Time was
ordered on March 3 , 2016 . It debuted on September 25 , 2016 , and concluded on May 14 , 2017 . In January 2017 , it was stated that the sixth season would end
the main storyline , and for a seventh season , the series would be softly rebooted with a new storyline .
</item 7>

<item 8>
Once Upon a Time (season 6)
In 1993 , a pixie flower awakens Snow and Charming from their cursed selves , but an awakened Rumplestiltskin tells them they must make a difficult decision to
ensure that Emma fulfills her destiny as the Savior . 129 18 `` Where Bluebirds Fly '' Michael Schultz David H. Goodman & Brigitte Hales April 23 , 2017 ( 2017
- 04 - 23 ) 2.69 In Zelena 's past , her childhood friend Stanum asks for her help in finding the Crimson Heart , a magical artifact that would be able to
restore his human form after having been cursed by the Wicked Witch of the North to slowly turn into tin . Zelena 's refusal to give up her magic leads to her
betraying Stanum , as she keeps the Heart and leaves him to become the Tin Man . In the Present , The Black Fairy tempts Zelena with an offer to join her , only
to have Zelena oppose her instead .
</item 8>

<item 9>
Once Upon a Time (season 6)
Cast and characters ( edit ) Main article : List of Once Upon a Time characters Regular ( edit ) Ginnifer Goodwin as Snow White / Mary Margaret Blanchard
Jennifer Morrison as Emma Swan Lana Parrilla as Evil Queen / Regina Mills Josh Dallas as Prince Charming / David Nolan Emilie de Ravin as Belle / Lacey Colin
O'Donoghue as Captain Hook / Killian Jones Jared S. Gilmore as Henry Mills Rebecca Mader as Wicked Witch of the West / Zelena Robert Carlyle as Rumplestiltskin
/ Mr. Gold Recurring ( edit ) Beverley Elliott as Widow Lucas / Granny Raphael Sbarge as Jiminy Cricket / Dr. Archie Hopper Lee Arenberg as Dreamy / Grumpy /
Leroy David Paul Grove as Doc Gabe Khouth as Sneezy / Mr. Clark Faustino Di Bauda as Sleepy / Walter Mig Macario as Bashful Geoff Gustafson as Stealthy Tony
Amendola as Geppetto / Marco Keegan Connor Tracy as the Blue Fairy / Mother Superior Eion Bailey as Pinocchio / August Booth David Anders as Victor Frankenstein
/ Dr.
</item 9>

<item 10>
Once Upon a Time (season 6)
132 133 21 22 `` The Final Battle '' Steve Pearlman Ralph Hemecker Edward Kitsis & Adam Horowitz May 14 , 2017 ( 2017 - 05 - 14 ) 2.95 Fiona 's curse alters
Storybrooke , institutionalizing Emma and leaving only Henry and Gold `` awake , '' while sending Emma 's other allies to their home realms . The Final Battle
begins over Emma 's belief ; if she stops believing in the realms of story , they will be consumed by the Darkness and cease to exist . If all the realms are
destroyed , Fiona would gain unchecked powers and be able to break the Laws of Magic at will . In the Enchanted Forest , the banished characters gather at
Regina 's castle ; David and Hook obtain a magic bean and the Evil Queen sacrifices herself , holding off the Darkness to delay the group 's destruction . Fiona
convinces Emma to destroy the book , but Henry hand - draws one that restores her belief in time to save everyone in the castle .
</item 10>

<item 11>
Once Upon a Time (season 6)
overall No. in season Title Directed by Written by Original air date U.S. viewers ( millions ) 112 `` The Savior '' Eagle Egilsson Edward Kitsis & Adam Horowitz
September 25 , 2016 ( 2016 - 09 - 25 ) 3.99 In the past , Aladdin , a `` Savior '' , is taunted by Jafar over the inevitable downfall of all Saviors . In
Storybrooke , refugees arrive from the Land of Untold Stories . Emma experiences tremors and visions ; an arrested Hyde helps her receive an oracle 's vision of
a hooded figure killing her . Guided by Morpheus , Gold enters Belle 's dreams to lift the sleeping curse ; he tries to renew their love , but she rejects him .
`` Morpheus '' reveals he is really their unborn son , and desired this outcome . Belle wakes and leaves Gold . Henry convinces Regina that Hades may have lied
about Robin Hood 's soul having been destroyed .
</item 11>

<item 12>
Once Upon a Time (season 6)
128 17 `` Awake '' Sharat Raju Andrew Chambliss & Leah Fong April 16 , 2017 ( 2017 - 04 - 16 ) 2.51 Regina works feverishly to wake Snow and Charming from the
Sleeping Curse . Gold comes face to face with the Black Fairy , the powerful enemy Emma must fight in the Final Battle . Hook , still in Neverland , meets up
with Tiger Lily , who gives him a piece of an ancient fairy wand to aid Emma in defeating the Black Fairy . Gold confronts the Black Fairy over her manipulating
Gideon with his heart and she maintains that Storybrooke would be destroyed if the two of them fought . A pixie flower allows Emma to open a doorway to
Neverland and rescue Hook , who then re-proposes properly . The townsfolk gather around Emma 's sleeping parents and each take small amounts of the Sleeping
Curse unto themselves , diluting it and allowing Snow and David to finally reunite .
</item 12>

<item 13>
Once Upon a Time (season 6)
Emma and Gideon finally meet for the battle , but Emma survives , choosing her own fate . Gideon retreats , proclaiming this far from over . Gold and Belle
decide to work together for the good of their son . 123 12 `` Murder Most Foul '' Morgan Beggs Jerome Schwartz & Jane Espenson March 12 , 2017 ( 2017 - 03 - 12
) 3.06 The events of how Robert , the father of David and James , was murdered are detailed in a flashback , in which Robert learns what happened to James after
he ran away from King George . With help from Rumple , he tracks him to Pleasure Island , but their reunion is cut short by King George , who orders Robert 's
execution . His death affects David in the present day after he sees visions of Robert and asks Hook to help him , despite his being reformed . When Hook
becomes concerned that David is taking this investigation too far by going after Albert , he intervenes and brings David back to sanity . Hook is also worried
about whether David will give him his blessing to marry Emma , but David does .
</item 13>

<item 14>
Once Upon a Time (season 6)
^ Jump up to : Abrams , Natalie ( May 11 , 2017 ) . `` Once Upon a Time : Rebecca Mader exiting after season 6 '' . Entertainment Weekly . Retrieved May 11 ,
2017 . ^ Jump up to : Abrams , Natalie ( May 12 , 2017 ) . `` Once Upon a Time : Ginnifer Goodwin , Josh Dallas , Emilie de Ravin and Jared Gilmore exit '' .
Entertainment Weekly . Retrieved May 12 , 2017 . ^ Jump up to : Adam Horowitz ( @ AdamHorowitzLA ) ( July 6 , 2016 ) . `` @ IdkiloveMinaj if they 're not , not
sure what they 're doing in Vancouver '' ( Tweet ) -- via Twitter . ^ Jump up to : Adam Horowitz ( @ AdamHorowitzLA ) ( May 29 , 2016 ) . `` @ Pirate_Mia I hope
you enjoy what we have in store for Hook and Emma next season ! '' ( Tweet ) -- via Twitter .
</item 14>

<item 15>
Once Upon a Time (season 6)
He creates a ruse to lead Rumple to his demise . Fearing he would not be able to follow through on protecting the villagers without Dark Magic , Rumple bestows
his dagger upon Baelfire as an insurance policy . Following a turbulent exchange and threat to frame Rumplestiltskin as a murderer , Beowulf retreats . Feeling
the pressure of his threat , Bae commands his father to kill him . Rumple later doses Bae with a memory potion to erase the ordeal from his mind and restore his
innocence . In Storybrooke , Rumple recognizes a familiar pattern in Gideon , who makes strides in his quest to kill Emma Swan at the cost of The Blue Fairy 's
vitality . Hook worries about the repercussions of telling Emma his newly unveiled secret . Meanwhile , Emma unknowingly forces a proposal after happening upon
Hook 's engagement ring . Robin of Locksley attempts to flee the town , but to no avail . The Evil Queen escapes her reptilian confinement and indoctrinates
Robin .
</item 15>

<item 16>
Once Upon a Time (season 6)
the Bow '' `` Nimue '' `` Birth '' `` The Bear King '' `` Broken Heart '' `` Swan Song '' `` Souls of the Departed '' `` Labor of Love '' `` Devil 's Due '' ``
The Brothers Jones '' `` Our Decay '' `` Her Handsome Hero '' `` Ruby Slippers '' `` Sisters '' `` Firebird '' `` Last Rites '' `` Only You '' `` An Untold
Story '' Season 6 `` The Savior '' `` A Bitter Draught '' `` The Other Shoe '' `` Strange Case '' `` Street Rats '' `` Dark Waters '' `` Heartless '' `` I 'll
Be Your Mirror '' `` Changelings '' `` Wish You Were Here '' `` Tougher Than the Rest '' `` Murder Most Foul '' `` Ill - Boding Patterns '' `` Page 23 '' `` A
Wondrous Place '' `` Mother 's Little Helper '' `` Awake '' `` Where Bluebirds Fly '' `` The Black Fairy '' `` The Song in Your Heart '' `` The Final Battle ''
Season 7 `` Hyperion Heights '' `` A Pirate 's Life '' `` The Garden of Forking Paths '' `` Beauty '' `` Greenbacks '' `` Wake Up Call '' `` Eloise Gardener ''
`` Pretty
</item 16>

<item 17>
Once Upon a Time (season 6)
2016 ) . `` Once Upon a Time Renewed for Season 6 '' . TVLine . United States : Penske Media Corporation . Retrieved March 3 , 2016 . Jump up ^ Stanhope , Kate
( June 28 , 2016 ) . `` ABC Announces Fall Premiere Dates '' . The Hollywood Reporter . Retrieved June 28 , 2016 . ^ Jump up to : Andreeva , Nellie ( January 10
, 2017 ) . `` ' Once Upon A Time ' : Current Narrative To Wrap At End Of Season 6 ; Will There Be Season 7 ? '' . Deadline . Retrieved April 25 , 2017 . ^ Jump
up to : Andreeva , Nellie ( May 8 , 2017 ) . `` Jennifer Morrison On Why She Is Leaving ' Once Upon a Time ' , Emma 's Final Battle & What 's Next '' . Deadline
. Retrieved May 9 , 2017 . ^ Jump up to : Abrams , Natalie ( May 11 , 2017 ) .
</item 17>

<item 18>
Once Upon a Time (season 6)
Existing fictional characters introduced to the series during the season include Aladdin , Princess Jasmine , the Count of Monte Cristo , Captain Nemo , Lady
Tremaine , Beowulf , Tiger Lily and the Tin Man . Original new characters include Gideon , the Black Fairy , Mary Lydgate , and Robert . The show also
reintroduced Jafar and Dr. Arthur Lydgate , who previously appeared in Once Upon a Time in Wonderland . This season also marks the final appearance of Emma Swan
( Jennifer Morrison ) as a series regular . Morrison announced she would be departing the series after the sixth - season finale , but if the series receives a
seventh season renewal she has agreed to appear in at least one episode . After serving as a series regular for two seasons , Rebecca Mader also announced that
season six would be her last on the show as a regular . Shortly after , Adam Horowitz and Edward Kitsis announced that original cast members Ginnifer Goodwin ,
Josh Dallas , and Jared Gilmore , as well as Emilie de Ravin who joined the main cast in season two , would also exit the show at the end of the season .
</item 18>

<item 19>
Once Upon a Time (season 6)
Regina is brought into the chaos by trying to stop her sister and they find the Black Fairy and Gideon in the crystal mines , with the Black Fairy tricking
Zelena into utilizing her unstable Dark Magic to strengthen her for the Final Battle . Realizing that there is nothing left for her back in Oz , Zelena decides
to help the residents fight back against the Black Fairy by using the Crimson Heart to give up her magic , thereby undoing the mess she made in the mines . Emma
then uses her magic and one of the crystals to bring Mother Superior out of her coma with some help from Regina and Zelena . 130 19 `` The Black Fairy '' Alrick
Riley Jerome Schwartz & Dana Horgan April 30 , 2017 ( 2017 - 04 - 30 ) 3.05 The origin of Rumplestiltskin 's true destiny is revealed , as his mother Fiona
learns from the Blue Fairy and Tiger Lily that he was destined to become The Savior . When Fiona fears for her son and chooses power over protecting Rumple , it
results in her becoming the Black Fairy , and the Blue Fairy banishing her to the Dark Realm .
</item 19>

<item 20>
Once Upon a Time (season 6)
Emma agrees to help Gideon kill the Black Fairy , but is double - crossed by Gideon and left to die at the hands of a giant spider . Gideon opens a portal with
the sword , allowing the Black Fairy to slip through into Storybrooke . Meanwhile in the Enchanted Forest , Hook wagers the Jolly Roger for a magic bean in a
game of cards with Blackbeard . As Blackbeard and Hook go through the portal , it malfunctions thanks to Gideon and the duo ends up in Neverland , on the run
from the remnants of Peter Pan 's Lost Boys . Back in Storybrooke , Henry experiences a disorienting shift in his Author powers , so he and Regina seek help
from the only person who can aid them : the previous Author , Isaac . Isaac reveals to Regina and Henry that they are nearing the end of the story in which the
savior must fight the Final Battle . Flashbacks reveal the abuses the Black Fairy inflicted on Gideon and that the Black Fairy ripped out Gideon 's heart and is
controlling him to kill Emma .
</item 20>
=== END ITEM id=96e2b03596e87586 ===

=== ITEM id=c8dcafd3f893bda7 ===
Gold sentences and facts:
Sentence 0: The Rolling Stones The Rolling Stones performing at Summerfest in Milwaukee in 2015 . Left to right : Charlie Watts , Ronnie Wood , Mick Jagger and Keith Richards Background information Origin London , England Genres Rock blues Years active 1962 -- present Labels Decca London Rolling Stones Virgin ABKCO Interscope Polydor Associated acts The New Barbarians Billy Preston Faces The Pretty Things John Mayall & the Bluesbreakers Bill Wyman 's Rhythm Kings Website rollingstones.com Members Mick Jagger Keith Richards Charlie Watts Ronnie Wood Past members Brian Jones Ian Stewart Dick Taylor Bill Wyman Mick Taylor
  Fact 0.0: The Rolling Stones performed at Summerfest in Milwaukee in 2015.
  Fact 0.1: The photo shows, from left to right, Charlie Watts, Ronnie Wood, Mick Jagger and Keith Richards.
  Fact 0.2: The Rolling Stones have origin London, England.
  Fact 0.3: The Rolling Stones' genres are rock and blues.
  Fact 0.4: The Rolling Stones have been active from 1962 to the present.
  Fact 0.5: The Rolling Stones' labels include Decca, London, Rolling Stones, Virgin, ABKCO, Interscope, and Polydor.
  Fact 0.6: The Rolling Stones' associated acts include The New Barbarians, Billy Preston, Faces, The Pretty Things, John Mayall & the Bluesbreakers, and Bill Wyman's Rhythm Kings.
  Fact 0.7: The Rolling Stones' website is rollingstones.com.
  Fact 0.8: The current members of the Rolling Stones are Mick Jagger, Keith Richards, Charlie Watts, and Ronnie Wood.
  Fact 0.9: The past members of the Rolling Stones include Brian Jones, Ian Stewart, Dick Taylor, Bill Wyman, and Mick Taylor.
Sentence 1: Mick Jagger -- vocals , harmonica , rhythm guitar , percussion , keyboards ( 1962 -- present ) Keith Richards -- rhythm and lead guitar , bass guitar , vocals ( 1962 -- present ) Charlie Watts -- drums , percussion ( 1963 -- present ) Ronnie Wood -- lead and rhythm guitar , bass guitar , backing vocals ( 1975 -- present )
  Fact 1.0: Mick Jagger plays vocals, harmonica, rhythm guitar, percussion, and keyboards, and has been active from 1962 to the present.
  Fact 1.1: Keith Richards plays rhythm and lead guitar, bass guitar, and vocals, and has been active from 1962 to the present.
  Fact 1.2: Charlie Watts plays drums and percussion, and has been active from 1963 to the present.
  Fact 1.3: Ronnie Wood plays lead and rhythm guitar, bass guitar, and backing vocals, and has been active from 1975 to the present.
Sentence 2: The Rolling Stones are an English rock band formed in London , England in 1962 . The first stable line - up consisted of Brian Jones ( guitar , harmonica ) , Mick Jagger ( lead vocals ) , Keith Richards ( guitar , backing vocals ) , Bill Wyman ( bass ) , Charlie Watts ( drums ) , and Ian Stewart ( piano ) . Stewart was removed from the official line - up in 1963 but continued as a touring member until his death in 1985 . Jones left the band less than a month before his death in 1969 , having already been replaced by Mick Taylor , who remained until 1974 . After Taylor left the band , Ronnie Wood took his place in 1975 and has been on guitar in tandem with Richards ever since . Following Wyman 's departure in 1993 , Darryl Jones joined as their touring bassist . Touring keyboardists for the band have been Nicky Hopkins ( 1967 -- 1982 ) , Ian McLagan ( 1978 -- 1981 ) , Billy Preston ( through the mid-1970s ) and Chuck Leavell ( 1982 -- present ) . The band was first led by Brian Jones , but after developing into the band 's songwriters , Jagger and Richards assumed leadership when Jones was dealing with personal troubles and legal issues .
  Fact 2.0: The Rolling Stones are an English rock band.
  Fact 2.1: The Rolling Stones were formed in London, England in 1962.
  Fact 2.2: The first stable line-up of the Rolling Stones consisted of Brian Jones, Mick Jagger, Keith Richards, Bill Wyman, Charlie Watts, and Ian Stewart.
  Fact 2.3: Brian Jones played guitar and harmonica in the first stable line-up.
  Fact 2.4: Mick Jagger was the lead vocalist in the first stable line-up.
  Fact 2.5: Keith Richards played guitar and backing vocals in the first stable line-up.
  Fact 2.6: Bill Wyman played bass in the first stable line-up.
  Fact 2.7: Charlie Watts played drums in the first stable line-up.
  Fact 2.8: Ian Stewart played piano in the first stable line-up.
  Fact 2.9: Ian Stewart was removed from the official line-up in 1963.
  Fact 2.10: Ian Stewart continued as a touring member of the Rolling Stones until his death in 1985.
  Fact 2.11: Brian Jones left the Rolling Stones less than a month before his death in 1969.
  Fact 2.12: Mick Taylor replaced Brian Jones in the band.
  Fact 2.13: Mick Taylor remained in the band until 1974.
  Fact 2.14: Ronnie Wood took Mick Taylor's place in 1975 after Taylor left the band.
  Fact 2.15: Ronnie Wood has been on guitar in tandem with Keith Richards ever since 1975.
  Fact 2.16: Darryl Jones joined the Rolling Stones as their touring bassist after Bill Wyman's departure in 1993.
  Fact 2.17: Bill Wyman departed from the Rolling Stones in 1993.
  Fact 2.18: Nicky Hopkins was a touring keyboardist for the Rolling Stones from 1967 to 1982.
  Fact 2.19: Ian McLagan was a touring keyboardist for the Rolling Stones from 1978 to 1981.
  Fact 2.20: Billy Preston was a touring keyboardist for the Rolling Stones through the mid-1970s.
  Fact 2.21: Chuck Leavell has been a touring keyboardist for the Rolling Stones since 1982.
  Fact 2.22: The band was first led by Brian Jones.
  Fact 2.23: Jagger and Richards became the band's songwriters.
  Fact 2.24: Jagger and Richards assumed leadership of the band when Brian Jones was dealing with personal troubles and legal issues.

Retrieved items:
<item 1>
The Rolling Stones
4 1968 -- 1972 : `` Back to basics '' 1.5 1972 -- 1977 : Critical fluctuations and Ronnie Wood 1.6 1978 -- 1982 : Commercial peak 1.7 1983 -- 1988 : Band
turmoil and solo efforts 1.8 1989 -- 1999 : Comeback , return to popularity , and record - breaking tours 1.9 2000 -- 2011 : A Bigger Bang and continued success
1.10 2012 -- present : 50th anniversary and covers album 2 Musical development 3 Legacy 4 Tours 5 Band members 6 Discography 7 See also 8 Notes 9 References 9.1
Footnotes 9.2 Sources 10 Further reading 11 External links History ( edit ) Early History ( edit ) Keith Richards and Mick Jagger became childhood friends and
classmates in 1950 in Dartford , Kent , before the Jagger family moved to Wilmington , five miles ( 8.05 km ) away , in 1954 .
</item 1>

<item 2>
The Rolling Stones
keyboards , piano , backing vocals ( 1962 -- 1993 ; guest 2012 ) Early members Dick Taylor -- bass guitar ( 1962 ) Ricky Fenson -- bass guitar ( 1962 -- 1963 )
Colin Golding -- bass guitar ( 1962 -- 1963 ) Tony Chapman -- drums ( 1962 -- 1963 ) Carlo Little -- drums ( 1962 -- 1963 ) Current touring members Chuck
Leavell -- keyboards , backing vocals ( 1982 -- present ) Bernard Fowler -- backing vocals , percussion ( 1989 -- present ) Darryl Jones -- bass guitar ,
backing vocals ( 1993 -- present ) Matt Clifford -- keyboards , French horn , musical integrator ( 1989 -- 1990 , 2012 -- present ) Tim Ries -- saxophone ,
keyboards ( 1999 -- present ) Karl Denson -- saxophone ( 2014 -- present ) Sasha Allen -- backing vocals , co-lead vocals on `` Gimme Shelter '' ( 2016 --
present ) Former touring musicians Bobby Keys -- saxophone ( 1969 -- 1973 ; 1981 -- 2014 ;
</item 2>

<item 3>
The Rolling Stones
The group sent a tape of their best recordings to Korner , who was favourably impressed . On 7 April , Korner visited Ealing Jazz Club , where they met the
members of Blues Incorporated , who included the slide guitarist Brian Jones , the keyboardist Ian Stewart and the drummer Charlie Watts . After a meeting with
Korner , Jagger and Richards started jamming with the group . Jones , no longer in a band , advertised for bandmates in Jazz Weekly , while Stewart found them a
practice space ; together they decided to start a band playing Chicago blues . Soon after , Jagger , Taylor and Richards left Blues Incorporated to join Jones
and Stewart . At the first rehearsal were also the guitarist Geoff Bradford and the vocalist Brian Knight , both of whom decided not to join the band , citing
objections to playing the Chuck Berry and Bo Diddley songs preferred by Jagger and Richards . In June 1962 the line - up of Jagger , Richards , Jones , Stewart
and Taylor was completed with the addition of the drummer Tony Chapman . According to Richards , Jones named the band during a phone call to Jazz News .
</item 3>

<item 4>
The Rolling Stones
The Rolling Stones - wikipedia The Rolling Stones Jump to : navigation , search `` Rolling Stones '' redirects here . For other uses , see Rolling Stones (
disambiguation ) . For the magazine , see Rolling Stone . The Rolling Stones The Rolling Stones performing at Summerfest in Milwaukee in 2015 . Left to right :
Charlie Watts , Ronnie Wood , Mick Jagger and Keith Richards Background information Origin London , England Genres Rock blues Years active 1962 -- present
Labels Decca London Rolling Stones Virgin ABKCO Interscope Polydor Associated acts The New Barbarians Billy Preston Faces The Pretty Things John Mayall & the
Bluesbreakers Bill Wyman 's Rhythm Kings Website rollingstones.com Members Mick Jagger Keith Richards Charlie Watts Ronnie Wood Past members Brian Jones Ian
Stewart Dick Taylor Bill Wyman Mick Taylor The Rolling Stones are an English rock band formed in London , England in 1962 . The first stable line - up consisted
of Brian Jones ( guitar , harmonica ) , Mick Jagger ( lead vocals ) , Keith Richards ( guitar , backing vocals ) , Bill Wyman ( bass ) , Charlie Watts ( drums )
, and Ian Stewart ( piano ) .
</item 4>

<item 5>
The Rolling Stones
Stewart was removed from the official line - up in 1963 but continued as a touring member until his death in 1985 . Jones left the band less than a month before
his death in 1969 , having already been replaced by Mick Taylor , who remained until 1974 . After Taylor left the band , Ronnie Wood took his place in 1975 and
has been on guitar in tandem with Richards ever since . Following Wyman 's departure in 1993 , Darryl Jones joined as their touring bassist . Touring
keyboardists for the band have been Nicky Hopkins ( 1967 -- 1982 ) , Ian McLagan ( 1978 -- 1981 ) , Billy Preston ( through the mid-1970s ) and Chuck Leavell (
1982 -- present ) . The band was first led by Brian Jones , but after developing into the band 's songwriters , Jagger and Richards assumed leadership when
Jones was dealing with personal troubles and legal issues .
</item 5>

<item 6>
The Rolling Stones
Gomelsky , who had no written agreement with the band , was not consulted . Initially , Oldham tried to apply the strategy used by Brian Epstein , the Beatles '
manager : making the band members wear suits . Later , he changed his mind and imagined a band which contrasted with the Beatles , featuring unmatched clothing
, long hair , an unclean appearance . He later said he wanted to make the Stones `` a raunchy , gamy , unpredictable bunch of undesirables '' and to ``
establish that the Stones were threatening , uncouth and animalistic '' . Stewart left the official line - up , but remained road manager and touring
keyboardist . On Stewart 's decision , Oldham later said `` Well , he just does n't look the part , and six is too many for ( fans ) to remember the faces in
the picture . '' Later , Oldham reduced the ages of the band members in publicity to make them appear as teenagers . Decca Records , which had declined to enter
into a deal with the Beatles , gave the Rolling Stones a recording contract with favourable terms .
</item 6>

<item 7>
The Rolling Stones
( 1972 ) Goats Head Soup ( 1973 ) It 's Only Rock ' n Roll ( 1974 ) Black and Blue ( 1976 ) Some Girls ( 1978 ) Emotional Rescue ( 1980 ) Tattoo You ( 1981 )
Undercover ( 1983 ) Dirty Work ( 1986 ) Steel Wheels ( 1989 ) Voodoo Lounge ( 1994 ) Bridges to Babylon ( 1997 ) A Bigger Bang ( 2005 ) Blue & Lonesome ( 2016 )
See also ( edit ) The Rolling Stones portal Book : The Rolling Stones The Rolling Stones Museum List of highest - grossing concert tours Notes ( edit ) Jump up
^ Mick Avory himself has categorically denied `` on many occasions '' that he played with the Rollin ' Stones that night . In fact he only rehearsed twice with
them in the Bricklayers Arms pub , before they became known as the Rollin ' Stones . Jump up ^ Wyman 's book Rolling With The Stones incorrectly states the band
played the Alcove club that night . Jump up ^ The comma in the title of the song was later dropped .
</item 7>

<item 8>
The Rolling Stones
bass guitar , vocals ( 1962 -- present ) Charlie Watts -- drums , percussion ( 1963 -- present ) Ronnie Wood -- lead and rhythm guitar , bass guitar , backing
vocals ( 1975 -- present ) Former members Brian Jones -- rhythm guitar , harmonica , keyboards , piano , backing vocals ( 1962 -- 1969 ; died 1969 ) Ian Stewart
-- keyboards , piano ( 1962 -- 1963 ; touring 1969 , 1975 -- 1976 , 1978 , 1981 -- 1982 ; died 1985 ) Mick Taylor -- lead guitar , bass guitar , backing vocals
( 1969 -- 1974 ; guest 1981 , 2012 -- 2014 ) Bill Wyman -- bass guitar , keyboards , piano , backing vocals ( 1962 -- 1993 ;
</item 8>

<item 9>
The Rolling Stones
According to Richards , Jones named the band during a phone call to Jazz News . When asked by a journalist for the band 's name , Jones saw a Muddy Waters LP
lying on the floor ; one of the tracks was `` Rollin ' Stone '' . 1962 -- 1964 : building a following ( edit ) The back room of what was the Crawdaddy Club in
Richmond , London where the Rolling Stones had their first residency in 1963 Jones , Jagger , Richards , Stewart and Taylor played a gig billed as `` the Rollin
' Stones '' on 12 July 1962 , at the Marquee Club in London . Shortly afterwards the band went on their first tour of the UK , which they called a `` training
ground '' tour , because it was a new experience for all of them . Their material included the Chicago blues as well as Chuck Berry and Bo Diddley songs . At
that time , the line - up included neither bassist Bill Wyman , who joined in December 1962 , nor drummer Charlie Watts , who joined in January 1963 , thus
completing the band 's original rhythm section .
</item 9>

<item 10>
The Rolling Stones
By 1963 they were finding their musical stride as well as popularity , and in 1964 two unscientific opinion polls rated them as Britain 's most popular group ,
even outranking the Beatles . The name of the band was changed shortly after their first gig to `` The Rolling Stones '' . The group 's then acting manager
Giorgio Gomelsky secured a Sunday afternoon residency at the Crawdaddy Club in Richmond in February 1963 , which , Gomelsky claimed , triggered an ``
international renaissance for the blues '' . In May 1963 , The Rolling Stones signed Andrew Loog Oldham as their manager ; he was a former publicist who had
been directed to the band by his previous clients , the Beatles . Because Oldham was only nineteen and had not reached the age of majority -- he was also
younger than anyone in the band -- he could not get an agent 's licence nor sign any contracts without his mother also signing . By necessity he joined with
booking agent Eric Easton in order to secure record financing and assistance booking venues . Gomelsky , who had no written agreement with the band , was not
consulted .
</item 10>
=== END ITEM id=c8dcafd3f893bda7 ===

=== ITEM id=68cf11efefeac8b5 ===
Gold sentences and facts:
Sentence 0: The video takes place with the band and the album 's two protagonists Christian ( Josh Boswell ) and Gloria ( Lisa Stelly ) taking refuge in a white room after robbing a bank . The police arrive outside the room and open fire through the window , to the couple 's terror . As bullets rain through the room , the band continues playing . Gloria picks up the phone and throws it into a fish tank . As the bullets continue to fly and tear apart the room , Christian and Gloria become calm and walk toward each other , unharmed by the bullets . They embrace and kiss as the room goes dark , recreating the 21st Century Breakdown cover art . As the song ends , the room lights up again , and they are still uninjured . After the room lights up , there are various shots of destruction in the room , including a shot of some of the writing on the walls . The writing includes an excerpt of the lyrics to `` 21 Guns '' , as well as those of the song `` See The Light '' which also appears on `` 21st Century Breakdown '' . The video may represent the meaning of the song in the 21st Century Breakdown story .
  Fact 0.0: The video features the band
  Fact 0.1: The video features the album's two protagonists, Christian and Gloria
  Fact 0.2: Christian is played by Josh Boswell
  Fact 0.3: Gloria is played by Lisa Stelly
  Fact 0.4: Christian and Gloria take refuge in a white room after robbing a bank
  Fact 0.5: The police arrive outside the room and open fire through the window
  Fact 0.6: The police fire to the couple's terror
  Fact 0.7: As bullets rain through the room, the band continues playing
  Fact 0.8: Gloria picks up the phone and throws it into a fish tank
  Fact 0.9: As the bullets continue to fly and tear apart the room, Christian and Gloria become calm
  Fact 0.10: Christian and Gloria walk toward each other, unharmed by the bullets
  Fact 0.11: Christian and Gloria embrace and kiss as the room goes dark
  Fact 0.12: The embrace and kiss recreate the 21st Century Breakdown cover art
  Fact 0.13: As the song ends, the room lights up again
  Fact 0.14: Christian and Gloria are still uninjured when the room lights up
  Fact 0.15: After the room lights up, there are various shots of destruction in the room
  Fact 0.16: The shots include a shot of some of the writing on the walls
  Fact 0.17: The writing includes an excerpt of the lyrics to 21 Guns
  Fact 0.18: The writing also includes lyrics of the song See The Light
  Fact 0.19: The song See The Light also appears on 21st Century Breakdown
  Fact 0.20: The video may represent the meaning of the song in the 21st Century Breakdown story

Retrieved items:
<item 1>
21 Guns (song)
Title Length 1 . `` 21 Guns '' 5 : 21 2 . `` Favorite Son '' ( Green Day 's contribution to the Rock Against Bush Vol. 2 compilation ) 2 : 13 3 . `` 21 Guns ''
( Studio 880 version ) 5 : 17 CD single / 7 '' single No . Title Length 1 . `` 21 Guns '' 5 : 21 2 . `` Favorite Son '' ( From `` Rock Against Bush Vol. 2 '' )
2 : 13 Promo CD No . Title Length 1 . `` 21 Guns '' ( Radio Edit ) 4 : 37 Musical cast version : Digital download / CD single No . Title Length 1 . `` 21 Guns
'' ( Green Day with the cast of American Idiot version ) 4 : 41 21 Guns EP No . Title Length 1 . `` 21 Guns '' ( Green Day with the cast of American Idiot
version ) 4 : 41 2 . `` 21 Guns '' ( Original version ) 5 : 21 3 .
</item 1>

<item 2>
21 Guns (song)
The video was released February 1 . The second version of the song with the cast of American Idiot features Stark Sands , John Gallagher Jr. , and Michael Esper
singing their respective solos instead of Armstrong . It was performed with Armstrong singing lead male vocals at the 52nd Grammy Awards . Live EP 21 Guns Live
EP EP by Green Day Released September 4 , 2009 Recorded July 25 , 2009 in Albany , New York ; July 28 , 2009 Madison Square Garden , New York Genre Pop punk ,
punk rock , alternative rock Length 17 : 52 Label Reprise Producer Green Day Green Day released a live EP for the song including live performances of `` Welcome
to Paradise '' , `` Brain Stew / Jaded '' and `` F.O.D. '' recorded live in Albany , New York and Madison Square Garden . This EP was released on the Australian
iTunes store , Amazon UK , and Napster . Track listing Original version : Digital download / Maxi CD No . Title Length 1 . `` 21 Guns '' 5 : 21 2 .
</item 2>

<item 3>
21 Guns (song)
British Phonographic Industry . Enter 21 Guns in the search field and then press Enter . Jump up ^ `` American single certifications -- Green Day -- 21 Guns ''
. Recording Industry Association of America . Retrieved October 13 , 2015 . If necessary , click Advanced , then click Format , then select Single , then click
SEARCH External links Lyrics of this song at MetroLyrics ( hide ) Green Day Billie Joe Armstrong Mike Dirnt Tré Cool Jason White John Kiffmeyer Studio albums 39
/ Smooth Kerplunk Dookie Insomniac Nimrod Warning American Idiot 21st Century Breakdown ¡ Uno ! ¡ Dos ! ¡ Tré ! Revolution Radio Live albums Live Tracks Tune In
, Tokyo ... Bullet in a Bible Awesome as Fuck Compilation albums 1,039 / Smoothed Out Slappy Hours International Superhits ! Shenanigans Green Day Demolicious
Greatest Hits : God 's Favorite Band EPs 1,000 Hours Slappy Sweet Children Last Night on Earth : Live in Tokyo Singles `` Longview '' `` Welcome to Paradise ''
`` Basket Case '' `` When I Come Around '' `` She '' `` J.A.R. '' `` Geek
</item 3>

<item 4>
21 Guns (song)
rockband.com . Archived from the original on April 25 , 2010 . Retrieved July 12 , 2010 . Jump up ^ `` 21 Guns Live EP '' . GreenDay.com . September 20 , 2009 .
Archived from the original on April 13 , 2010 . Retrieved July 12 , 2010 . Jump up ^ `` 21 Guns Video '' . Green Day.com . June 5 , 2009 . Archived from the
original on June 8 , 2011 . Retrieved July 12 , 2010 . Jump up ^ `` 2009 MTV Video Music Awards Winners '' . MTV . Retrieved July 12 , 2010 . Jump up ^ `` Green
Day -- making of 21 Guns video '' . MySpace Video . June 23 , 2009 . Archived from the original on July 2 , 2009 . Retrieved July 12 , 2010 . Jump up ^ `` Press
Release '' . GreenDay.com . November 13 , 2009 .
</item 4>

<item 5>
21 Guns (song)
21 Guns ( song ) - wikipedia 21 Guns ( song ) Jump to : navigation , search `` 21 Guns '' Single by Green Day from the album 21st Century Breakdown Released May
25 , 2009 ( digital download ) July 14 , 2009 ( CD single ) Format Digital download , CD single , vinyl Recorded 2008 Genre Alternative rock Length 5 : 21 Label
Reprise Songwriter ( s ) Billie Joe Armstrong , David Bowie , Mike Dirnt , and Tré Cool Producer ( s ) Butch Vig and Green Day Green Day singles chronology ``
Know Your Enemy '' ( 2009 ) `` 21 Guns '' ( 2009 ) `` East Jesus Nowhere '' ( 2009 ) `` Know Your Enemy '' ( 2009 ) `` 21 Guns '' ( 2009 ) `` East Jesus Nowhere
'' ( 2009 ) Audio sample file help `` 21 Guns '' is a song by American punk rock band Green Day . It was released as the second single from their eighth album ,
21st Century Breakdown .
</item 5>

<item 6>
21 Guns (song)
The video may represent the meaning of the song in the 21st Century Breakdown story . Musical cast version `` 21 Guns '' Single by Green Day and the cast of
American Idiot from the album American Idiot : The Original Broadway Cast Recording B - side `` Like a Rolling Stone ( Bob Dylan Cover ) '' Released December 3
, 2009 Format Digital download , CD single Recorded 2009 Genre Alternative rock Length 4 : 41 Label Reprise Songwriter ( s ) Billie Joe Armstrong , David Bowie
, Mike Dirnt , and Tré Cool Producer ( s ) Green Day Green Day and the cast of American Idiot singles chronology `` 21 Guns '' ( 2009 ) `` When It 's Time '' (
2010 ) `` 21 Guns ( Musical Cast Version ) '' ( 2010 ) `` When It 's Time '' ( 2010 ) Green Day has recorded two versions of `` 21 Guns '' with the cast of
American Idiot . The recording was produced by Billie Joe Armstrong . The recording with Armstrong singing the male solo parts was released on December 3 to
Spinner.com and also released for digital download on December 22 .
</item 6>

<item 7>
21 Guns (song)
GreenDay.com . November 13 , 2009 . Archived from the original on April 13 , 2010 . Retrieved July 12 , 2010 . Jump up ^ `` Press Release '' . GreenDay.com .
December 2 , 2009 . Archived from the original on June 8 , 2011 . Retrieved July 12 , 2010 . Jump up ^ Officially released video Green Day -- 21 Guns ( Cast
Version ) on YouTube Jump up ^ `` Get The New 21 Guns EP In Itunes Now '' . GreenDay.com . February 2 , 2010 . Archived from the original on June 8 , 2011 .
Retrieved July 12 , 2010 . Jump up ^ `` Australian-charts.com -- Green Day -- 21 Guns '' . ARIA Top 50 Singles . Retrieved October 27 , 2017 . Jump up ^ ``
Austriancharts.at -- Green Day -- 21 Guns '' ( in German ) . Ö3 Austria Top 40 . Retrieved October 27 , 2017 .
</item 7>

<item 8>
21 Guns (song)
Retrieved June 16 , 2012 . Jump up ^ `` Green Day -- 21 Guns ( CD ) at Discogs '' . Discogs . Retrieved June 16 , 2012 . Jump up ^ `` Transformers : Revenge of
the Fallen Soundtrack '' . digiRAMA . Archived from the original on June 29 , 2009 . Retrieved July 12 , 2010 . Jump up ^ `` MTV Games , Harmonix & Warner Bros.
/ Reprise Records Partner With Green Day to Bring Their Music Exclusively to Rock Band / / News / / Rock Band '' . Rockband.com . Retrieved August 21 , 2009 .
Jump up ^ `` SkinnyLove21 's Journal -- The Vampire Diaries Soundtrack , Season 1 '' . last.fm. April 16 , 2010 . Archived from the original on August 18 , 2010
. Retrieved July 12 , 2010 . Jump up ^ `` '' 21 Guns '' -- Green Day `` . rockband.com . Archived from the original on April 25 , 2010 .
</item 8>

<item 9>
21 Guns (song)
Top 40 Singles . Retrieved October 27 , 2017 . Jump up ^ `` Green Day -- 21 Guns . Polish Singles Chart '' . Jump up ^ `` Spanishcharts.com -- Green Day -- 21
Guns '' Canciones Top 50 . Retrieved October 27 , 2017 . Jump up ^ `` Swedishcharts.com -- Green Day -- 21 Guns '' . Singles Top 100 . Retrieved October 27 ,
2017 . Jump up ^ `` Swisscharts.com -- Green Day -- 21 Guns '' . Swiss Singles Chart . Retrieved October 27 , 2017 . Jump up ^ `` Green Day : Artist Chart
History '' . Official Charts Company . Retrieved October 27 , 2017 . Jump up ^ `` Green Day Chart History ( Hot 100 ) '' . Billboard . Retrieved October 27 ,
2017 . Jump up ^ `` Green Day Chart History ( Pop Songs ) '' . Billboard . Retrieved October 27 , 2017 . Jump up ^ `` Green Day Chart History ( Adult Pop Songs
) '' . Billboard .
</item 9>

<item 10>
21 Guns (song)
It became available for download on the music video game series Rock Band on July 7 , 2009 , along with the songs `` East Jesus Nowhere '' and `` Know Your
Enemy . The song was featured in episode 6 of The Vampire Diaries . The song is featured in the video game Green Day : Rock Band and is downloadable content for
the Rock Band series . A live version was also released on 21 Guns Live EP in September 2009 . Music video A music video was directed by Marc Webb and filmed in
Los Angeles on June 6 , 2009 . It premiered on MySpace on Monday , June 22 , 2009 at midnight EDT . A shorter version of the video also exists , which is set to
the radio edit of the song . It is the third Green Day video to feature touring guitarist Jason White performing with the band , following `` Wake Me Up When
September Ends '' and `` Working Class Hero '' . He is also seen briefly in the music videos for `` When I Come Around '' and `` Jesus of Suburbia '' but he is
not performing with the band .
</item 10>
=== END ITEM id=68cf11efefeac8b5 ===

=== ITEM id=35aa03fc89af4a5d ===
Gold sentences and facts:
Sentence 0: Captain : Christopher Jones . About age 50 , of Harwich , a seaport in Essex , England , which was also the port of his ship Mayflower . He and his ship were veterans of the European cargo business , often carrying wine to England , but neither had ever crossed the Atlantic . By June 1620 , he and the Mayflower had been hired for the Pilgrims voyage by their business agents in London , Thomas Weston of the Merchant Adventurers and Robert Cushman . Historical marker in London honoring the Mayflower and Captain Jones .
  Fact 0.0: Christopher Jones was the captain of the Mayflower.
  Fact 0.1: Christopher Jones was about age 50.
  Fact 0.2: Christopher Jones was from Harwich, a seaport in Essex, England.
  Fact 0.3: Harwich was also the port of Christopher Jones's ship, the Mayflower.
  Fact 0.4: Christopher Jones and the Mayflower were veterans of the European cargo business.
  Fact 0.5: Christopher Jones and the Mayflower often carried wine to England.
  Fact 0.6: Neither Christopher Jones nor the Mayflower had ever crossed the Atlantic.
  Fact 0.7: By June 1620, Christopher Jones and the Mayflower had been hired for the Pilgrims' voyage by their business agents in London.
  Fact 0.8: Thomas Weston of the Merchant Adventurers was one of the business agents in London who hired the Mayflower for the Pilgrims' voyage.
  Fact 0.9: Robert Cushman was one of the business agents in London who hired the Mayflower for the Pilgrims' voyage.
  Fact 0.10: There is a historical marker in London honoring the Mayflower.
  Fact 0.11: There is a historical marker in London honoring Captain Jones.
Sentence 1: Captain Jones became master of the Mayflower 11 years prior to the Pilgrims ' voyage , sailing the ship cross-Channel taking English woolens to France and bringing French wine to London . In addition , he had also transported hats , hemp , Spanish salt , hops , and vinegar to Norway , and may have taken the Mayflower whaling in the North Atlantic in the Greenland area . She had traveled to Mediterranean ports , being then owned by Christopher Nichols , Robert Child , Thomas Short , and Christopher Jones , the ship 's master . In 1620 , Jones and Robert Child still owned their quarter shares in the ship , and it was from them that Thomas Weston chartered her in the summer of 1620 to undertake the Pilgrim voyage . Weston had a significant role in the Mayflower voyage , due to his membership in the Company of Merchant Adventurers , and he eventually traveled to the Plymouth Colony himself .
  Fact 1.0: Captain Jones became master of the Mayflower 11 years before the Pilgrims' voyage.
  Fact 1.1: Captain Jones sailed the Mayflower cross-Channel taking English woolens to France.
  Fact 1.2: Captain Jones sailed the Mayflower bringing French wine to London.
  Fact 1.3: Captain Jones also transported hats, hemp, Spanish salt, hops, and vinegar to Norway.
  Fact 1.4: Captain Jones may have taken the Mayflower whaling in the North Atlantic in the Greenland area.
  Fact 1.5: The Mayflower had traveled to Mediterranean ports.
  Fact 1.6: The Mayflower was owned by Christopher Nichols, Robert Child, Thomas Short, and Christopher Jones.
  Fact 1.7: Christopher Jones was the ship's master.
  Fact 1.8: In 1620, Christopher Jones still owned a quarter share in the Mayflower.
  Fact 1.9: In 1620, Robert Child still owned a quarter share in the Mayflower.
  Fact 1.10: Thomas Weston chartered the Mayflower from Jones and Child in the summer of 1620 to undertake the Pilgrim voyage.
  Fact 1.11: Weston had a significant role in the Mayflower voyage due to his membership in the Company of Merchant Adventurers.
  Fact 1.12: Thomas Weston eventually traveled to the Plymouth Colony himself.
Sentence 2: Aft on the main deck in the stern was the cabin for Master Christopher Jones , measuring about ten by seven feet ( 3 m × 2.1 m ) . Forward of that was the steerage room , which housed a whipstaff ( tiller extension ) for sailing control ; not a wheel , as in later ships . Also here was the ship 's compass and probably also berths for the ship 's officers . Forward of the steerage room was the capstan , a vertical axle used to pull in ropes or cables . Far forward on the main deck , just aft of the bow , was the forecastle space where the ship 's cook prepared meals for the crew ; it may also have been where the ship 's sailors slept .
  Fact 2.0: The cabin for Master Christopher Jones was aft on the main deck in the stern.
  Fact 2.1: The cabin for Master Christopher Jones measured about ten by seven feet (3 m × 2.1 m).
  Fact 2.2: The steerage room was forward of the cabin.
  Fact 2.3: The steerage room housed a whipstaff (tiller extension) for sailing control.
  Fact 2.4: The whipstaff was not a wheel, unlike in later ships.
  Fact 2.5: The ship's compass was also in the same area as the steerage room.
  Fact 2.6: The ship probably also had berths for the ship's officers in the steerage room area.
  Fact 2.7: The capstan was forward of the steerage room.
  Fact 2.8: The capstan was a vertical axle used to pull in ropes or cables.
  Fact 2.9: The forecastle space was far forward on the main deck, just aft of the bow.
  Fact 2.10: The ship's cook prepared meals for the crew in the forecastle space.
  Fact 2.11: The ship's sailors may also have slept in the forecastle space.

Retrieved items:
<item 1>
Mayflower
There were 102 passengers , and the crew is estimated to have been about 30 , but the exact number is unknown . This voyage has become an iconic story in some
of the earliest annals of American history , with its story of death and of survival in the harsh New England winter environment . The culmination of the voyage
in the signing of the Mayflower Compact was an event which established a rudimentary form of democracy , with each member contributing to the welfare of the
community . There was a second ship named Mayflower that made the London to Plymouth , Massachusetts voyage several times . Contents ( hide ) 1 Mayflower
structure and layout 1.1 General layout 1.1. 1 Main deck 1.1. 2 Gun deck 1.1. 3 Gun deck armament 1.1.
</item 1>

<item 2>
Mayflower
Other items included most of their clothing and bedding . The hold also stored the passengers ' personal weapons and military equipment -- armor , muskets ,
gunpowder , and shot , as well as swords and bandoliers . It also stored all the tools that the Pilgrims would need , as well as all the equipment and utensils
needed to prepare meals in the New World . It is also known that some Pilgrims loaded trade goods on board , including Isaac Allerton , William Mullins , and
possibly others ; these also most likely were stored in the cargo hold . Early history It is not known when and where the Mayflower was built , but it is likely
that she was launched at Harwich in the county of Essex , England . She was designated as `` of Harwich '' in the Port Books of 1609 -- 11 , although later
known as `` of London '' . Harwich was also the birthplace of Mayflower master Christopher Jones about 1570 . Captain Jones became master of the Mayflower 11
years prior to the Pilgrims ' voyage , sailing the ship cross-Channel taking English woolens to France and bringing French wine to London .
</item 2>

<item 3>
Mayflower
He was an early investor in the Virginia Company , being named in the Second Virginia Charter of 1609 . He was possibly from Harwich in Essex , the hometown of
Captain Jones . Masters Mate : Andrew Williamson Masters Mate : John Parker Surgeon : Doctor Giles Heale . The surgeon on board the Mayflower was never
mentioned by Bradford , but his identity was well established . He was essential in providing comfort to all who died or were made ill that first winter . He
was a young man from Drury Lane in the parish of St. Giles in the Field , London who had completed his apprenticeship with the Barber - Surgeons in the previous
year . On February 21 , 1621 , he was a witness to the death - bed will of William Mullins . He survived the first winter and returned to London on the
Mayflower in April 1621 , where he began his medical practice and worked as a surgeon until his death in 1653 . Cooper : John Alden . Alden was a 21 - year -
old from Harwich in Essex and a distant relative of Captain Jones . He hired on apparently while the Mayflower was anchored at Southampton Waters .
</item 3>

<item 4>
Mayflower
In addition , he had also transported hats , hemp , Spanish salt , hops , and vinegar to Norway , and may have taken the Mayflower whaling in the North Atlantic
in the Greenland area . She had traveled to Mediterranean ports , being then owned by Christopher Nichols , Robert Child , Thomas Short , and Christopher Jones
, the ship 's master . In 1620 , Jones and Robert Child still owned their quarter shares in the ship , and it was from them that Thomas Weston chartered her in
the summer of 1620 to undertake the Pilgrim voyage . Weston had a significant role in the Mayflower voyage , due to his membership in the Company of Merchant
Adventurers , and he eventually traveled to the Plymouth Colony himself . There were 26 vessels bearing the same name as the Pilgrim ship in the Port Books of
England in the reign of James I ( 1603 -- 1625 ) , and the reason for this popularity of the name has never been found . One particular Mayflower that has
caused historical confusion is a Mayflower erroneously identified as one of the 1620 Pilgrims .
</item 4>

<item 5>
Mayflower
It was now early September , and they had no choice but to abandon the Speedwell and make a determination on her passengers . This was a dire event , as the
ship had wasted vital funds and was considered very important to the future success of their settlement in America . Both ships returned to Plymouth , where
some of the Speedwell passengers joined the Mayflower and others returned to Holland . The Mayflower then continued on her voyage to America , and the Speedwell
was sold soon afterwards . Mayflower carried 102 passengers plus a crew of 25 to 30 officers and men , bringing the total to approximately 130 . According to
William Bradford , Speedwell was refitted and `` made many voyages ... to the great profit of her owners . '' Bradford later implied that the Speedwell 's
master used `` cunning and deceit '' to abort the voyage , possibly by causing leaks in the ship and motivated by a fear of starving to death in America .
Mayflower sets sail For more details on acquisition of the ship and the planning of the voyage , see Pilgrims ( Plymouth Colony ) . In early September , western
gales began to make the North Atlantic a dangerous place for sailing .
</item 5>

<item 6>
Mayflower
( 2006 ) . The Mayflower and Her Passengers . Indiana : Xlibris . External links Wikimedia Commons has media related to Mayflower . Wikisource has the text of
the 1911 Encyclopædia Britannica article Mayflower . Mayflower and Plymouth History Mayflower 400 Women of the Mayflower and Plymouth Colony by Mary Soule
Googins , read before the Medford Historical Society , December 19 , 1921 Pilgrim Hall Museum of Plymouth , Massachusetts General Society of Mayflower
Descendants The Mayflower And Her Log ; Azel Ames , Project Gutenberg edition . The Mayflower And Her Log ; Azel Ames , Internet Archive edition . Exact arrival
site of the Mayflower on Satellite Map and NOAA Chart on BlooSee The Mayflower II Contemporary photos of Plymouth 's Barbican and the Mayflower Steps Pilgrims
Point , Plymouth ( UK ) A photo of the modern - day Mayflower Steps Arch and Pilgrims Point `` Mayflower , The '' . Encyclopedia Americana. 1920 . ( hide )
Mayflower passengers and related topics General Mayflower List of Mayflower passengers Captain Christopher Jones Mayflower passengers who died at sea November /
December
</item 6>

<item 7>
Mayflower
At his death , his estate consisted of extensive footwear and other items of clothing , and made his daughter Priscilla and her husband John Alden quite
prosperous . No cattle or beasts of draft or burden were brought on the journey , but there were pigs , goats , and poultry . Some passengers brought family
pets such as cats and birds . Peter Browne took his large bitch mastiff , and John Goodman brought along his spaniel . Mayflower officers , crew , and others
According to author Charles Banks , the officers and crew of the Mayflower consisted of a captain , four mates , four quartermasters , surgeon , carpenter ,
cooper , cooks , boatswains , gunners , and about 36 men before the mast , making a total of about 50 . The entire crew stayed with the Mayflower in Plymouth
through the winter of 1620 -- 1621 , and about half of them died during that time . The remaining crewmen returned to England on the Mayflower , which sailed
for London on April 5 , 1621 . Crew members per various sources Banks states that the crew totaled 36 men before the mast and 14 officers , making a total of 50
.
</item 7>

<item 8>
Mayflower
In 1624 , Thomas Russell supposedly added to part of a farmhouse already there with timbers from a ship , believed to be from the Pilgrim ship Mayflower ,
bought from a shipbreaker 's yard in Rotherhithe . The well - preserved structure was a tourist attraction , receiving visitors each year from all over the
world and particularly from America , but it is now privately owned and not open to the public . Second Mayflower Another ship called the Mayflower made a
voyage from London to Plymouth Colony in 1629 carrying 35 passengers , many from the Pilgrim congregation in Leiden that organized the first voyage . This was
not the same ship that made the original voyage with the first settlers . This voyage began in May and reached Plymouth in August . This ship also made the
crossing from England to America in 1630 ( as part of the Winthrop Fleet ) , 1633 , 1634 , and 1639 . It attempted the trip again in 1641 , departing London in
October of that year under master John Cole , with 140 passengers bound for Virginia . It never arrived . On October 18 , 1642 , a deposition was made in
England regarding the loss .
</item 8>

<item 9>
Mayflower
She also carried 12 artillery pieces ( eight minions and four sakers ) , as the Pilgrims feared that they might need to defend themselves against enemy European
forces , as well as the natives . The Mayflower Memorial in Southampton The passage was a miserable one , with huge waves constantly crashing against the ship
's topside deck until a key structural support timber fractured . The passengers had already suffered agonizing delays , shortages of food , and other shortages
, and they were now called upon to provide assistance to the ship 's carpenter in repairing the fractured main support beam . This was repaired with the use of
a metal mechanical device called a jackscrew , which had been loaded on board to help in the construction of settler homes . It was now used to secure the beam
to keep it from cracking further , making the ship seaworthy enough . The crew of the Mayflower had some devices to assist them en route , such as a compass for
navigation , as well as a log and line system to measure speed in nautical miles per hour ( knots ) . Time was measured with the ancient method of an hourglass
.
</item 9>

<item 10>
Mayflower
He was named in Mourt 's Relation , London 1622 , under a date of January 12 , 1621 as a leader of an expedition to rescue Pilgrims lost in the forest for
several days while searching for housing - roof thatch . It is unknown in what capacity he came to the Mayflower and his given name is unknown . The title of ``
Master '' indicates that he was a person of some authority and prominence in the company . He may have been a principal officer of the Mayflower . No more is
known of him ; he may have returned to England on the Mayflower 's April 1621 voyage or died of the illnesses that affected so many that first winter . Later
history Three of Mayflower 's owners applied to the Admiralty court for an appraisal of the ship on May 4 , 1624 , two years after Captain Jones ' death in 1622
; one of these applicants was Jones ' widow Mrs. Josian ( Joan ) Jones . This appraisal probably was made to determine the valuation of the ship for the purpose
of settling the estate of its late master .
</item 10>

<item 11>
Mayflower
See also Biography portal Billericay , where the Pilgrim Fathers met prior to the voyage Leigh - on - Sea , where the Mayflower was outfitted Pilgrims (
Plymouth Colony ) Puritan migration to New England ( 1620 -- 40 ) Plymouth Adventure ( directed by Clarence Brown , 1952 ) Mayflower : The Pilgrims ' Adventure
( 1979 ) Mayflower II , a replica of the Mayflower in Plymouth , Massachusetts Speedwell ( 1577 ship ) References Jump up ^ Folsom , George . et al. Historical
Magazine : and Notes and Queries Concerning the Antiquities , History , and Biography of America . ( C.B. Richardson , 1867 ) page 277 ^ Jump up to : Johnson
2006 , p. 33 . Jump up ^ Bertrand Brown , ' To Celebrate the 300th Anniversary of America 's Origin ' , The Journal of Education `` , Vol. 92 , No. 6 ( Trustees
of Boston University , August 1920 ) , p.
</item 11>

<item 12>
Mayflower
Mayflower List of Mayflower passengers Captain Christopher Jones Mayflower passengers who died at sea November / December 1620 Mayflower passengers who died in
the winter of 1620 -- 21 The More family Cole 's Hill Mayflower Compact signatories Pilgrims Plymouth Colony Of Plymouth Plantation Mourt 's Relation
Separatists Priscilla ( Mullins ) Alden Isaac Allerton Mary Allerton William Bradford Dorothy Bradford Love Brewster William Brewster Peter Browne William
Butten John Carver ( Plymouth Colony governor ) James Chilton Mary Chilton Francis Cooke Humility Cooper John Crackston Edward Doty Moses Fletcher Edward Fuller
Samuel Fuller John Howland Degory Priest Thomas Rogers Henry Samson George Soule Edward Tilley John Tilley Thomas Tinker John Turner William White Resolved
White Peregrine White Edward Winslow Other passengers John Alden John Billington Francis Eaton Constance Hopkins Elizabeth Hopkins Oceanus Hopkins Stephen
Hopkins Christopher Martin Elinor More Jasper More Mary More Richard More William Mullins Myles Standish Richard Warren Native American associates Squanto
Samoset Hobbamock Massasoit Corbitant Related Speedwell Fortune passengers The Anne and Little James passengers Plymouth Rock The Mayflower Society Mayflower
House Museum Pilgrim Hall Museum Mayflower
</item 12>

<item 13>
Mayflower
This ship was partly owned by John Vassall and was outfitted for Queen Elizabeth in 1588 , during the time of the Spanish Armada , a war for which Vassall
outfitted several ships . However , there are no records of Vassall 's Mayflower after 1594 . The identity of Captain Jones 's Mayflower is based on records of
the time of her home port , her tonnage ( est. 180 -- 200 tons ) , and the master 's name in 1620 in order to avoid confusion with the many other Mayflower
ships . Records dating from August 1609 first note Christopher Jones as master and part owner of the Mayflower when his ship was chartered for a voyage from
London to Trondheim in Norway and back to London . The ship lost an anchor on her return , due to bad weather , and made short delivery of her cargo of herrings
. Litigation resulted , and this was still proceeding in 1612 . Christopher Jones is described in a document of January 1611 as being `` of Harwich '' , and his
ship is called the Mayflower of Harwich ( in the county of Essex ) .
</item 13>

<item 14>
Mayflower
Mayflower - wikipedia Mayflower Jump to : navigation , search For other ships , see Mayflower ( ship ) . For other uses , see Mayflower ( disambiguation ) .
Mayflower in Plymouth Harbor by William Halsall ( 1882 ) Name : Mayflower Owner : Christopher Jones ( 1⁄4 of the ship ) Maiden voyage : Before 1609 Out of
service : 1622 -- 1624 Fate : most likely taken apart by Rotherhithe shipbreaker c. 1624 . General characteristics Class and type : Dutch cargo fluyt Tonnage :
180 tons + Length : c. 80 -- 90 ft ( 24 -- 27.5 m ) on deck , 100 -- 110 ft ( 30 -- 33.5 m ) overall . Decks : Around 4 Capacity : Unknown , but carried c. 135
people during the historical voyage to what they would call Plymouth Colony The Mayflower was an English ship that famously transported the first English
Puritans , known today as the Pilgrims , from Plymouth , England to the New World in 1620 .
</item 14>

<item 15>
Mayflower
Or some of the records of the period may have been lost . Voyage Speedwell and Mayflower Mayflower arrived in the `` Cape Cod fishhook '' , 11 November 1620 (
satellite photo , 1997 ) Approximately 65 passengers embarked the Mayflower in the middle of July 1620 at its home port in the Rotherhithe district of London on
the Thames river . The ship then proceeded down the Thames into the English Channel and then on to the south coast of England to anchor at Southampton Water .
The Mayflower waited there for a rendezvous on July 22 with the Speedwell . Speedwell was coming from Holland with English separatist Puritans , members of the
Leiden congregation who had been living in Holland to escape religious persecution in England . The two ships set sail for America around August 5 , but the
Speedwell sprang a leak shortly after , and the two ships were brought into Dartmouth for repairs . They made a new start after the repairs , and they were more
than 200 miles ( 320 km ) beyond Land 's End at the southwestern tip of England when Speedwell sprang another leak .
</item 15>

<item 16>
Mayflower
Nathaniel Philbrick estimates between 20 and 30 sailors in her crew whose names are unknown . Nick Bunker states that Mayflower had a crew of at least 17 and
possibly as many as 30 . Caleb Johnson states that the ship carried a crew of about 30 men , but the exact number is unknown . Officers and crew Captain :
Christopher Jones . About age 50 , of Harwich , a seaport in Essex , England , which was also the port of his ship Mayflower . He and his ship were veterans of
the European cargo business , often carrying wine to England , but neither had ever crossed the Atlantic . By June 1620 , he and the Mayflower had been hired
for the Pilgrims voyage by their business agents in London , Thomas Weston of the Merchant Adventurers and Robert Cushman . Historical marker in London honoring
the Mayflower and Captain Jones . Masters Mate : John Clark ( Clarke ) , Pilot . By age 45 in 1620 , Clark already had greater adventures than most other
mariners of that dangerous era . His piloting career began in England about 1609 .
</item 16>

<item 17>
Mayflower
Mary 's church . By 1624 , she was no longer useful as a ship ; her subsequent fate is unknown , but she was probably broken up about that time . Passengers For
more details on the passenger list , see List of passengers on the Mayflower . Some families traveled together , while some men came alone , leaving families in
England and Leiden . Two wives on board were pregnant ; Elizabeth Hopkins gave birth to son Oceanus while at sea , and Susanna White gave birth to son Peregrine
in late November while the ship was anchored in Cape Cod Harbor . He is historically recognized as the first European child born in the New England area . One
child died during the voyage , and there was one stillbirth during the construction of the colony . According to the Mayflower passenger list , just over a
third of the passengers were Puritan Separatists who sought to break away from the established Church of England and create a society along the lines of their
religious ideals . Others were hired hands , servants , or farmers recruited by London merchants , all originally destined for the Colony of Virginia .
</item 17>

<item 18>
Mayflower
Time was measured with the ancient method of an hourglass . Arrival in America On November 9 , 1620 , they sighted present - day Cape Cod . They spent several
days trying to sail south to their planned destination of the Colony of Virginia , where they had obtained permission to settle from the Company of Merchant
Adventurers . However , strong winter seas forced them to return to the harbor at Cape Cod hook , well north of the intended area , where they anchored on
November 11 . The settlers wrote and signed the Mayflower Compact after the ship dropped anchor at Cape Cod , in what is now Provincetown Harbor , in order to
establish legal order and to quell increasing strife within the ranks . On Monday , November 27 , an exploring expedition was launched under the direction of
Capt . Christopher Jones to search for a suitable settlement site . As master of the Mayflower , Jones was not required to assist in the search , but he
apparently thought it in his best interest to assist the search expedition . There were 34 persons in the open shallop : 24 passengers and 10 sailors .
</item 18>

<item 19>
Mayflower
The Mayflower lay in New Plymouth harbor through the winter of 1620 -- 21 , then set sail for England on April 5 , 1621 , her empty hold ballasted with stones
from the Plymouth Harbor shore . As with the Pilgrims , her sailors had been decimated by disease . Jones had lost his boatswain , his gunner , three
quartermasters , the cook , and more than a dozen sailors . The Mayflower made excellent time on her voyage back to England . The westerly winds that had
buffeted her coming out pushed her along going home , and she arrived at the home port of Rotherhithe in London on May 6 , 1621 , less than half the time that
it had taken her to sail to America . '' Jones died after coming back from a voyage to France on March 5 , 1622 , at about age 52 . For the next two years , the
Mayflower lay at her berth in Rotherhithe , not far from Jones ' grave at St. Mary 's church .
</item 19>

<item 20>
Mayflower
He then writes about how they decided to relocate to Plymouth after a difficult encounter with the Nausets at First Encounter Beach in December 1620 . However ,
the only contemporary account of events , William Bradford 's History of Plymouth Plantation , records only that the pilgrims took `` some '' of the corn , to
show to others back at the boat , leaving the rest . They later took what they needed from another store of grain , but paid the natives back in six months ,
and there was no resulting conflict . Also there was found more of their corn and of their beans of various colors ; the corn and beans they brought away ,
purposing to give them full satisfaction when they should meet with any of them as , about some six months afterward they did , to their good content . First
winter During the winter , the passengers remained on board the Mayflower , suffering an outbreak of a contagious disease described as a mixture of scurvy ,
pneumonia , and tuberculosis . When it ended , only 53 passengers remained -- just over half ; half of the crew died , as well .
</item 20>
=== END ITEM id=35aa03fc89af4a5d ===
