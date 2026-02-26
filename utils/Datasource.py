import math
import warnings
from typing import Tuple, Literal, TypeAlias, Dict

import pandas as pd
import numpy as np

RAW_INTERVIEWS = 'data/interviews.csv'                       # Raw file from Survey-Tool (SoSciSurvey)

NEA_DESCRIPTOR = 'data/suite-for-nearest.csv'                # Task Descriptor CSV for T_{NEA}
FAR_DESCRIPTOR = 'data/suite-for-farthest.csv'               # Task Descriptor CSV for T_{FAR}
OOT_DESCRIPTOR = 'data/suite-for-out-of-two.csv'             # Task Descriptor CSV for T_{OOT}
CLU_DESCRIPTOR = 'data/suite-for-clustering.csv'                 # Task Descriptor CSV for T_{CLU}

RT_THRESHOLD = 30000                                         # Threshold applied to response time. Responses above this threshold are filtered.

AxisType: TypeAlias = Literal['open'] | Literal['closed']
TaskType: TypeAlias = Literal['nea'] | Literal['far'] | Literal['oot'] | Literal['clu']

class Datasource:

    #######################################################################################
    #                                                                                     #
    # Mappings of Stimuli-Code from the Survey Tool to the stimuli-code in the database   #
    #                                                                                     #
    #######################################################################################
    nea_open_quest_dict = {
        'S101': 'quest_open_ooa_10_4',
        'S102': 'quest_open_ooa_10_6',
        'S103': 'quest_open_ooa_10_7',
        'S104': 'quest_open_ooa_10_12',
        'S105': 'quest_open_ooa_10_13',
        'S106': 'quest_open_ooa_10_17',
        'S107': 'quest_open_ooa_10_18',
        'S108': 'quest_open_ooa_10_20',
        'S109': 'quest_open_ooa_10_24',
        'S110': 'quest_open_ooa_10_26',
        'S111': 'quest_open_ooa_10_29',
        'S112': 'quest_open_ooa_10_30',
        'S113': 'quest_open_ooa_10_38',
        'S114': 'quest_open_ooa_10_42',
        'S115': 'quest_open_ooa_10_44',
        'S116': 'quest_open_ooa_10_48',
        'S117': 'quest_open_ooa_10_52',
        'S118': 'quest_open_ooa_10_53',
        'S119': 'quest_open_ooa_10_60',
        'S120': 'quest_open_ooa_10_61',
        'S121': 'quest_open_ooa_10_70',
        'S122': 'quest_open_ooa_10_72',
        'S123': 'quest_open_ooa_10_73',
        'S124': 'quest_open_ooa_10_80',
        'S125': 'quest_open_ooa_10_86',
        'S126': 'quest_open_ooa_10_87',
        'S127': 'quest_open_ooa_10_89',
        'S128': 'quest_open_ooa_10_90',
        'S129': 'quest_open_ooa_10_92',
        'S130': 'quest_open_ooa_10_96',
        'S131': 'quest_open_ooa_10_97',
        'S132': 'quest_open_ooa_10_98',
        'S133': 'quest_open_ooa_10_99',
        'S134': 'quest_open_ooa_20_6',
        'S135': 'quest_open_ooa_20_8',
        'S136': 'quest_open_ooa_20_21',
        'S137': 'quest_open_ooa_20_22',
        'S138': 'quest_open_ooa_20_24',
        'S139': 'quest_open_ooa_20_25',
        'S140': 'quest_open_ooa_20_28',
        'S141': 'quest_open_ooa_20_31',
        'S142': 'quest_open_ooa_20_33',
        'S143': 'quest_open_ooa_20_38',
        'S144': 'quest_open_ooa_20_40',
        'S145': 'quest_open_ooa_20_41',
        'S146': 'quest_open_ooa_20_45',
        'S147': 'quest_open_ooa_20_46',
        'S148': 'quest_open_ooa_20_48',
        'S149': 'quest_open_ooa_20_49',
        'S150': 'quest_open_ooa_20_50',
        'S151': 'quest_open_ooa_20_51',
        'S152': 'quest_open_ooa_20_54',
        'S153': 'quest_open_ooa_20_58',
        'S154': 'quest_open_ooa_20_60',
        'S155': 'quest_open_ooa_20_62',
        'S156': 'quest_open_ooa_20_67',
        'S157': 'quest_open_ooa_20_68',
        'S158': 'quest_open_ooa_20_69',
        'S159': 'quest_open_ooa_20_75',
        'S160': 'quest_open_ooa_20_76',
        'S161': 'quest_open_ooa_20_77',
        'S162': 'quest_open_ooa_20_78',
        'S163': 'quest_open_ooa_20_80',
        'S164': 'quest_open_ooa_20_81',
        'S165': 'quest_open_ooa_20_84',
        'S166': 'quest_open_ooa_20_90',
        'S167': 'quest_open_ooa_20_92',
        'S168': 'quest_open_ooa_20_94',
        'S169': 'quest_open_ooa_20_96',
        'S170': 'quest_open_ooa_20_99',
        'S171': 'quest_open_ooa_40_1',
        'S172': 'quest_open_ooa_40_3',
        'S173': 'quest_open_ooa_40_7',
        'S174': 'quest_open_ooa_40_17',
        'S175': 'quest_open_ooa_40_18',
        'S176': 'quest_open_ooa_40_19',
        'S177': 'quest_open_ooa_40_21',
        'S178': 'quest_open_ooa_40_22',
        'S179': 'quest_open_ooa_40_23',
        'S180': 'quest_open_ooa_40_24',
        'S181': 'quest_open_ooa_40_27',
        'S182': 'quest_open_ooa_40_29',
        'S183': 'quest_open_ooa_40_35',
        'S184': 'quest_open_ooa_40_38',
        'S185': 'quest_open_ooa_40_39',
        'S186': 'quest_open_ooa_40_40',
        'S187': 'quest_open_ooa_40_59',
        'S188': 'quest_open_ooa_40_61',
        'S189': 'quest_open_ooa_40_65',
        'S190': 'quest_open_ooa_40_66',
        'S191': 'quest_open_ooa_40_67',
        'S192': 'quest_open_ooa_40_74',
        'S193': 'quest_open_ooa_40_76',
        'S194': 'quest_open_ooa_40_78',
        'S195': 'quest_open_ooa_40_80',
        'S196': 'quest_open_ooa_40_88',
        'S197': 'quest_open_ooa_40_91',
        'S198': 'quest_open_ooa_40_92',
        'S199': 'quest_open_ooa_40_99',
        'S201': 'quest_open_ooa_10_0',
        'S202': 'quest_open_ooa_10_3',
        'S203': 'quest_open_ooa_10_5',
        'S204': 'quest_open_ooa_10_8',
        'S205': 'quest_open_ooa_10_10',
        'S206': 'quest_open_ooa_10_11',
        'S207': 'quest_open_ooa_10_15',
        'S208': 'quest_open_ooa_10_19',
        'S209': 'quest_open_ooa_10_25',
        'S210': 'quest_open_ooa_10_27',
        'S211': 'quest_open_ooa_10_28',
        'S212': 'quest_open_ooa_10_32',
        'S213': 'quest_open_ooa_10_39',
        'S214': 'quest_open_ooa_10_40',
        'S215': 'quest_open_ooa_10_43',
        'S216': 'quest_open_ooa_10_46',
        'S217': 'quest_open_ooa_10_49',
        'S218': 'quest_open_ooa_10_54',
        'S219': 'quest_open_ooa_10_55',
        'S220': 'quest_open_ooa_10_58',
        'S221': 'quest_open_ooa_10_62',
        'S222': 'quest_open_ooa_10_69',
        'S223': 'quest_open_ooa_10_71',
        'S224': 'quest_open_ooa_10_76',
        'S225': 'quest_open_ooa_10_77',
        'S226': 'quest_open_ooa_10_79',
        'S227': 'quest_open_ooa_10_81',
        'S228': 'quest_open_ooa_10_83',
        'S229': 'quest_open_ooa_10_88',
        'S230': 'quest_open_ooa_10_93',
        'S231': 'quest_open_ooa_10_94',
        'S232': 'quest_open_ooa_20_5',
        'S233': 'quest_open_ooa_20_7',
        'S234': 'quest_open_ooa_20_11',
        'S235': 'quest_open_ooa_20_15',
        'S236': 'quest_open_ooa_20_16',
        'S237': 'quest_open_ooa_20_19',
        'S238': 'quest_open_ooa_20_27',
        'S239': 'quest_open_ooa_20_32',
        'S240': 'quest_open_ooa_20_35',
        'S241': 'quest_open_ooa_20_37',
        'S242': 'quest_open_ooa_20_42',
        'S243': 'quest_open_ooa_20_43',
        'S244': 'quest_open_ooa_20_55',
        'S245': 'quest_open_ooa_20_59',
        'S246': 'quest_open_ooa_20_63',
        'S247': 'quest_open_ooa_20_64',
        'S248': 'quest_open_ooa_20_65',
        'S249': 'quest_open_ooa_20_66',
        'S250': 'quest_open_ooa_20_72',
        'S251': 'quest_open_ooa_20_73',
        'S252': 'quest_open_ooa_20_79',
        'S253': 'quest_open_ooa_20_86',
        'S254': 'quest_open_ooa_20_88',
        'S255': 'quest_open_ooa_20_89',
        'S256': 'quest_open_ooa_20_91',
        'S257': 'quest_open_ooa_20_93',
        'S258': 'quest_open_ooa_20_98',
        'S259': 'quest_open_ooa_40_5',
        'S260': 'quest_open_ooa_40_6',
        'S261': 'quest_open_ooa_40_9',
        'S262': 'quest_open_ooa_40_10',
        'S263': 'quest_open_ooa_40_12',
        'S264': 'quest_open_ooa_40_13',
        'S265': 'quest_open_ooa_40_15',
        'S266': 'quest_open_ooa_40_25',
        'S267': 'quest_open_ooa_40_26',
        'S268': 'quest_open_ooa_40_28',
        'S269': 'quest_open_ooa_40_30',
        'S270': 'quest_open_ooa_40_33',
        'S271': 'quest_open_ooa_40_34',
        'S272': 'quest_open_ooa_40_42',
        'S273': 'quest_open_ooa_40_45',
        'S274': 'quest_open_ooa_40_46',
        'S275': 'quest_open_ooa_40_47',
        'S276': 'quest_open_ooa_40_53',
        'S277': 'quest_open_ooa_40_54',
        'S278': 'quest_open_ooa_40_55',
        'S279': 'quest_open_ooa_40_58',
        'S280': 'quest_open_ooa_40_62',
        'S281': 'quest_open_ooa_40_63',
        'S282': 'quest_open_ooa_40_64',
        'S283': 'quest_open_ooa_40_69',
        'S284': 'quest_open_ooa_40_71',
        'S285': 'quest_open_ooa_40_82',
        'S286': 'quest_open_ooa_40_83',
        'S287': 'quest_open_ooa_40_86',
        'S288': 'quest_open_ooa_40_93',
        'S289': 'quest_open_ooa_40_94',
        'S290': 'quest_open_ooa_40_95',
        'S291': 'quest_open_ooa_40_96',
        'S292': 'quest_open_ooa_40_97',
        'S293': 'quest_open_ooa_40_98'
    }
    nea_closed_quest_dict = {
        'S301': 'quest_closed_ooa_10_2',
        'S302': 'quest_closed_ooa_10_4',
        'S303': 'quest_closed_ooa_10_10',
        'S304': 'quest_closed_ooa_10_19',
        'S305': 'quest_closed_ooa_10_20',
        'S306': 'quest_closed_ooa_10_23',
        'S307': 'quest_closed_ooa_10_25',
        'S308': 'quest_closed_ooa_10_36',
        'S309': 'quest_closed_ooa_10_43',
        'S310': 'quest_closed_ooa_10_48',
        'S311': 'quest_closed_ooa_10_50',
        'S312': 'quest_closed_ooa_10_53',
        'S313': 'quest_closed_ooa_10_62',
        'S314': 'quest_closed_ooa_10_68',
        'S315': 'quest_closed_ooa_10_70',
        'S316': 'quest_closed_ooa_10_73',
        'S317': 'quest_closed_ooa_10_75',
        'S318': 'quest_closed_ooa_10_77',
        'S319': 'quest_closed_ooa_10_79',
        'S320': 'quest_closed_ooa_10_80',
        'S321': 'quest_closed_ooa_10_81',
        'S322': 'quest_closed_ooa_10_82',
        'S323': 'quest_closed_ooa_10_84',
        'S324': 'quest_closed_ooa_10_85',
        'S325': 'quest_closed_ooa_10_89',
        'S326': 'quest_closed_ooa_10_91',
        'S327': 'quest_closed_ooa_10_98',
        'S328': 'quest_closed_ooa_20_1',
        'S329': 'quest_closed_ooa_20_6',
        'S330': 'quest_closed_ooa_20_8',
        'S331': 'quest_closed_ooa_20_18',
        'S332': 'quest_closed_ooa_20_28',
        'S333': 'quest_closed_ooa_20_32',
        'S334': 'quest_closed_ooa_20_38',
        'S335': 'quest_closed_ooa_20_41',
        'S336': 'quest_closed_ooa_20_42',
        'S337': 'quest_closed_ooa_20_44',
        'S338': 'quest_closed_ooa_20_45',
        'S339': 'quest_closed_ooa_20_50',
        'S340': 'quest_closed_ooa_20_52',
        'S341': 'quest_closed_ooa_20_53',
        'S342': 'quest_closed_ooa_20_54',
        'S343': 'quest_closed_ooa_20_63',
        'S344': 'quest_closed_ooa_20_78',
        'S345': 'quest_closed_ooa_20_86',
        'S346': 'quest_closed_ooa_20_90',
        'S347': 'quest_closed_ooa_20_91',
        'S348': 'quest_closed_ooa_20_96',
        'S349': 'quest_closed_ooa_20_99',
        'S350': 'quest_closed_ooa_40_9',
        'S351': 'quest_closed_ooa_40_16',
        'S352': 'quest_closed_ooa_40_22',
        'S353': 'quest_closed_ooa_40_23',
        'S354': 'quest_closed_ooa_40_24',
        'S355': 'quest_closed_ooa_40_26',
        'S356': 'quest_closed_ooa_40_33',
        'S357': 'quest_closed_ooa_40_37',
        'S358': 'quest_closed_ooa_40_38',
        'S359': 'quest_closed_ooa_40_42',
        'S360': 'quest_closed_ooa_40_51',
        'S361': 'quest_closed_ooa_40_53',
        'S362': 'quest_closed_ooa_40_57',
        'S363': 'quest_closed_ooa_40_64',
        'S364': 'quest_closed_ooa_40_67',
        'S365': 'quest_closed_ooa_40_69',
        'S366': 'quest_closed_ooa_40_73',
        'S367': 'quest_closed_ooa_40_75',
        'S368': 'quest_closed_ooa_40_84',
        'S369': 'quest_closed_ooa_40_85',
        'S370': 'quest_closed_ooa_40_91',
        'S401': 'quest_closed_ooa_10_0',
        'S402': 'quest_closed_ooa_10_1',
        'S403': 'quest_closed_ooa_10_3',
        'S404': 'quest_closed_ooa_10_5',
        'S405': 'quest_closed_ooa_10_11',
        'S406': 'quest_closed_ooa_10_14',
        'S407': 'quest_closed_ooa_10_22',
        'S408': 'quest_closed_ooa_10_30',
        'S409': 'quest_closed_ooa_10_32',
        'S410': 'quest_closed_ooa_10_38',
        'S411': 'quest_closed_ooa_10_41',
        'S412': 'quest_closed_ooa_10_44',
        'S413': 'quest_closed_ooa_10_45',
        'S414': 'quest_closed_ooa_10_52',
        'S415': 'quest_closed_ooa_10_54',
        'S416': 'quest_closed_ooa_10_55',
        'S417': 'quest_closed_ooa_10_56',
        'S418': 'quest_closed_ooa_10_57',
        'S419': 'quest_closed_ooa_10_61',
        'S420': 'quest_closed_ooa_10_64',
        'S421': 'quest_closed_ooa_10_66',
        'S422': 'quest_closed_ooa_10_69',
        'S423': 'quest_closed_ooa_10_71',
        'S424': 'quest_closed_ooa_10_72',
        'S425': 'quest_closed_ooa_10_76',
        'S426': 'quest_closed_ooa_10_83',
        'S427': 'quest_closed_ooa_10_86',
        'S428': 'quest_closed_ooa_10_87',
        'S429': 'quest_closed_ooa_10_96',
        'S430': 'quest_closed_ooa_20_0',
        'S431': 'quest_closed_ooa_20_3',
        'S432': 'quest_closed_ooa_20_9',
        'S433': 'quest_closed_ooa_20_11',
        'S434': 'quest_closed_ooa_20_14',
        'S435': 'quest_closed_ooa_20_15',
        'S436': 'quest_closed_ooa_20_20',
        'S437': 'quest_closed_ooa_20_21',
        'S438': 'quest_closed_ooa_20_23',
        'S439': 'quest_closed_ooa_20_24',
        'S440': 'quest_closed_ooa_20_25',
        'S441': 'quest_closed_ooa_20_26',
        'S442': 'quest_closed_ooa_20_30',
        'S443': 'quest_closed_ooa_20_33',
        'S444': 'quest_closed_ooa_20_37',
        'S445': 'quest_closed_ooa_20_48',
        'S446': 'quest_closed_ooa_20_55',
        'S447': 'quest_closed_ooa_20_56',
        'S448': 'quest_closed_ooa_20_57',
        'S449': 'quest_closed_ooa_20_60',
        'S450': 'quest_closed_ooa_20_62',
        'S451': 'quest_closed_ooa_20_67',
        'S452': 'quest_closed_ooa_20_68',
        'S453': 'quest_closed_ooa_20_70',
        'S454': 'quest_closed_ooa_20_73',
        'S455': 'quest_closed_ooa_20_75',
        'S456': 'quest_closed_ooa_20_77',
        'S457': 'quest_closed_ooa_20_79',
        'S458': 'quest_closed_ooa_20_80',
        'S459': 'quest_closed_ooa_20_83',
        'S460': 'quest_closed_ooa_20_88',
        'S461': 'quest_closed_ooa_20_92',
        'S462': 'quest_closed_ooa_20_93',
        'S463': 'quest_closed_ooa_20_95',
        'S464': 'quest_closed_ooa_40_2',
        'S465': 'quest_closed_ooa_40_6',
        'S466': 'quest_closed_ooa_40_7',
        'S467': 'quest_closed_ooa_40_10',
        'S468': 'quest_closed_ooa_40_11',
        'S469': 'quest_closed_ooa_40_18',
        'S470': 'quest_closed_ooa_40_20',
        'S471': 'quest_closed_ooa_40_21',
        'S472': 'quest_closed_ooa_40_25',
        'S473': 'quest_closed_ooa_40_28',
        'S474': 'quest_closed_ooa_40_30',
        'S475': 'quest_closed_ooa_40_31',
        'S476': 'quest_closed_ooa_40_34',
        'S477': 'quest_closed_ooa_40_41',
        'S478': 'quest_closed_ooa_40_48',
        'S479': 'quest_closed_ooa_40_50',
        'S480': 'quest_closed_ooa_40_55',
        'S481': 'quest_closed_ooa_40_59',
        'S482': 'quest_closed_ooa_40_60',
        'S483': 'quest_closed_ooa_40_61',
        'S484': 'quest_closed_ooa_40_63',
        'S485': 'quest_closed_ooa_40_70',
        'S486': 'quest_closed_ooa_40_71',
        'S487': 'quest_closed_ooa_40_72',
        'S488': 'quest_closed_ooa_40_74',
        'S489': 'quest_closed_ooa_40_76',
        'S490': 'quest_closed_ooa_40_79',
        'S491': 'quest_closed_ooa_40_81',
        'S492': 'quest_closed_ooa_40_86',
        'S493': 'quest_closed_ooa_40_90',
        'S494': 'quest_closed_ooa_40_92',
        'S495': 'quest_closed_ooa_40_94',
        'S496': 'quest_closed_ooa_40_95',
        'S497': 'quest_closed_ooa_40_96',
        'S498': 'quest_closed_ooa_40_97',
        'S499': 'quest_closed_ooa_40_99'
    }

    far_open_quest_dict = {
        'D101': 'quest_open_ooa_10_9',
        'D102': 'quest_open_ooa_10_13',
        'D103': 'quest_open_ooa_10_18',
        'D104': 'quest_open_ooa_10_20',
        'D105': 'quest_open_ooa_10_24',
        'D106': 'quest_open_ooa_10_29',
        'D107': 'quest_open_ooa_10_30',
        'D108': 'quest_open_ooa_10_34',
        'D109': 'quest_open_ooa_10_36',
        'D110': 'quest_open_ooa_10_37',
        'D111': 'quest_open_ooa_10_38',
        'D112': 'quest_open_ooa_10_44',
        'D113': 'quest_open_ooa_10_45',
        'D114': 'quest_open_ooa_10_57',
        'D115': 'quest_open_ooa_10_64',
        'D116': 'quest_open_ooa_10_65',
        'D117': 'quest_open_ooa_10_66',
        'D118': 'quest_open_ooa_10_68',
        'D119': 'quest_open_ooa_10_72',
        'D120': 'quest_open_ooa_10_78',
        'D121': 'quest_open_ooa_10_80',
        'D122': 'quest_open_ooa_10_82',
        'D123': 'quest_open_ooa_10_89',
        'D124': 'quest_open_ooa_10_92',
        'D125': 'quest_open_ooa_10_96',
        'D126': 'quest_open_ooa_10_98',
        'D127': 'quest_open_ooa_20_1',
        'D128': 'quest_open_ooa_20_2',
        'D129': 'quest_open_ooa_20_3',
        'D130': 'quest_open_ooa_20_4',
        'D131': 'quest_open_ooa_20_6',
        'D132': 'quest_open_ooa_20_8',
        'D133': 'quest_open_ooa_20_14',
        'D134': 'quest_open_ooa_20_17',
        'D135': 'quest_open_ooa_20_18',
        'D136': 'quest_open_ooa_20_21',
        'D137': 'quest_open_ooa_20_22',
        'D138': 'quest_open_ooa_20_23',
        'D139': 'quest_open_ooa_20_24',
        'D140': 'quest_open_ooa_20_25',
        'D141': 'quest_open_ooa_20_26',
        'D142': 'quest_open_ooa_20_28',
        'D143': 'quest_open_ooa_20_30',
        'D144': 'quest_open_ooa_20_33',
        'D145': 'quest_open_ooa_20_34',
        'D146': 'quest_open_ooa_20_38',
        'D147': 'quest_open_ooa_20_40',
        'D148': 'quest_open_ooa_20_44',
        'D149': 'quest_open_ooa_20_46',
        'D150': 'quest_open_ooa_20_49',
        'D151': 'quest_open_ooa_20_50',
        'D152': 'quest_open_ooa_20_51',
        'D153': 'quest_open_ooa_20_52',
        'D154': 'quest_open_ooa_20_54',
        'D155': 'quest_open_ooa_20_56',
        'D156': 'quest_open_ooa_20_60',
        'D157': 'quest_open_ooa_20_67',
        'D158': 'quest_open_ooa_20_68',
        'D159': 'quest_open_ooa_20_74',
        'D160': 'quest_open_ooa_20_78',
        'D161': 'quest_open_ooa_20_81',
        'D162': 'quest_open_ooa_20_83',
        'D163': 'quest_open_ooa_20_85',
        'D164': 'quest_open_ooa_20_90',
        'D165': 'quest_open_ooa_20_94',
        'D166': 'quest_open_ooa_20_96',
        'D167': 'quest_open_ooa_20_97',
        'D168': 'quest_open_ooa_20_99',
        'D169': 'quest_open_ooa_40_2',
        'D170': 'quest_open_ooa_40_4',
        'D171': 'quest_open_ooa_40_17',
        'D172': 'quest_open_ooa_40_18',
        'D173': 'quest_open_ooa_40_19',
        'D174': 'quest_open_ooa_40_20',
        'D175': 'quest_open_ooa_40_21',
        'D176': 'quest_open_ooa_40_22',
        'D177': 'quest_open_ooa_40_27',
        'D178': 'quest_open_ooa_40_29',
        'D179': 'quest_open_ooa_40_32',
        'D180': 'quest_open_ooa_40_40',
        'D181': 'quest_open_ooa_40_48',
        'D182': 'quest_open_ooa_40_50',
        'D183': 'quest_open_ooa_40_52',
        'D184': 'quest_open_ooa_40_59',
        'D185': 'quest_open_ooa_40_60',
        'D186': 'quest_open_ooa_40_65',
        'D187': 'quest_open_ooa_40_66',
        'D188': 'quest_open_ooa_40_68',
        'D189': 'quest_open_ooa_40_70',
        'D190': 'quest_open_ooa_40_74',
        'D191': 'quest_open_ooa_40_75',
        'D192': 'quest_open_ooa_40_78',
        'D193': 'quest_open_ooa_40_79',
        'D194': 'quest_open_ooa_40_80',
        'D195': 'quest_open_ooa_40_85',
        'D196': 'quest_open_ooa_40_87',
        'D197': 'quest_open_ooa_40_89',
        'D198': 'quest_open_ooa_40_92',
        'D199': 'quest_open_ooa_40_99',
        'D201': 'quest_open_ooa_10_0',
        'D202': 'quest_open_ooa_10_3',
        'D203': 'quest_open_ooa_10_5',
        'D204': 'quest_open_ooa_10_8',
        'D205': 'quest_open_ooa_10_10',
        'D206': 'quest_open_ooa_10_11',
        'D207': 'quest_open_ooa_10_15',
        'D208': 'quest_open_ooa_10_19',
        'D209': 'quest_open_ooa_10_25',
        'D210': 'quest_open_ooa_10_27',
        'D211': 'quest_open_ooa_10_28',
        'D212': 'quest_open_ooa_10_32',
        'D213': 'quest_open_ooa_10_39',
        'D214': 'quest_open_ooa_10_40',
        'D215': 'quest_open_ooa_10_43',
        'D216': 'quest_open_ooa_10_46',
        'D217': 'quest_open_ooa_10_49',
        'D218': 'quest_open_ooa_10_54',
        'D219': 'quest_open_ooa_10_55',
        'D220': 'quest_open_ooa_10_58',
        'D221': 'quest_open_ooa_10_62',
        'D222': 'quest_open_ooa_10_69',
        'D223': 'quest_open_ooa_10_71',
        'D224': 'quest_open_ooa_10_76',
        'D225': 'quest_open_ooa_10_77',
        'D226': 'quest_open_ooa_10_79',
        'D227': 'quest_open_ooa_10_81',
        'D228': 'quest_open_ooa_10_83',
        'D229': 'quest_open_ooa_10_88',
        'D230': 'quest_open_ooa_10_93',
        'D231': 'quest_open_ooa_10_94',
        'D232': 'quest_open_ooa_20_5',
        'D233': 'quest_open_ooa_20_7',
        'D234': 'quest_open_ooa_20_11',
        'D235': 'quest_open_ooa_20_15',
        'D236': 'quest_open_ooa_20_16',
        'D237': 'quest_open_ooa_20_19',
        'D238': 'quest_open_ooa_20_27',
        'D239': 'quest_open_ooa_20_32',
        'D240': 'quest_open_ooa_20_35',
        'D241': 'quest_open_ooa_20_37',
        'D242': 'quest_open_ooa_20_42',
        'D243': 'quest_open_ooa_20_43',
        'D244': 'quest_open_ooa_20_55',
        'D245': 'quest_open_ooa_20_59',
        'D246': 'quest_open_ooa_20_63',
        'D247': 'quest_open_ooa_20_64',
        'D248': 'quest_open_ooa_20_65',
        'D249': 'quest_open_ooa_20_66',
        'D250': 'quest_open_ooa_20_72',
        'D251': 'quest_open_ooa_20_73',
        'D252': 'quest_open_ooa_20_79',
        'D253': 'quest_open_ooa_20_86',
        'D254': 'quest_open_ooa_20_88',
        'D255': 'quest_open_ooa_20_89',
        'D256': 'quest_open_ooa_20_91',
        'D257': 'quest_open_ooa_20_93',
        'D258': 'quest_open_ooa_20_98',
        'D259': 'quest_open_ooa_40_5',
        'D260': 'quest_open_ooa_40_6',
        'D261': 'quest_open_ooa_40_9',
        'D262': 'quest_open_ooa_40_10',
        'D263': 'quest_open_ooa_40_12',
        'D264': 'quest_open_ooa_40_13',
        'D265': 'quest_open_ooa_40_15',
        'D266': 'quest_open_ooa_40_25',
        'D267': 'quest_open_ooa_40_26',
        'D268': 'quest_open_ooa_40_28',
        'D269': 'quest_open_ooa_40_30',
        'D270': 'quest_open_ooa_40_33',
        'D271': 'quest_open_ooa_40_34',
        'D272': 'quest_open_ooa_40_42',
        'D273': 'quest_open_ooa_40_45',
        'D274': 'quest_open_ooa_40_46',
        'D275': 'quest_open_ooa_40_47',
        'D276': 'quest_open_ooa_40_53',
        'D277': 'quest_open_ooa_40_54',
        'D278': 'quest_open_ooa_40_55',
        'D279': 'quest_open_ooa_40_58',
        'D280': 'quest_open_ooa_40_62',
        'D281': 'quest_open_ooa_40_63',
        'D282': 'quest_open_ooa_40_64',
        'D283': 'quest_open_ooa_40_69',
        'D284': 'quest_open_ooa_40_71',
        'D285': 'quest_open_ooa_40_82',
        'D286': 'quest_open_ooa_40_83',
        'D287': 'quest_open_ooa_40_86',
        'D288': 'quest_open_ooa_40_93',
        'D289': 'quest_open_ooa_40_94',
        'D290': 'quest_open_ooa_40_95',
        'D291': 'quest_open_ooa_40_96',
        'D292': 'quest_open_ooa_40_97',
        'D293': 'quest_open_ooa_40_98'
    }
    far_closed_quest_dict = {
        'D301': 'quest_closed_ooa_10_0',
        'D302': 'quest_closed_ooa_10_5',
        'D303': 'quest_closed_ooa_10_9',
        'D304': 'quest_closed_ooa_10_17',
        'D305': 'quest_closed_ooa_10_19',
        'D306': 'quest_closed_ooa_10_20',
        'D307': 'quest_closed_ooa_10_23',
        'D308': 'quest_closed_ooa_10_25',
        'D309': 'quest_closed_ooa_10_28',
        'D310': 'quest_closed_ooa_10_31',
        'D311': 'quest_closed_ooa_10_34',
        'D312': 'quest_closed_ooa_10_38',
        'D313': 'quest_closed_ooa_10_43',
        'D314': 'quest_closed_ooa_10_45',
        'D315': 'quest_closed_ooa_10_50',
        'D316': 'quest_closed_ooa_10_51',
        'D317': 'quest_closed_ooa_10_52',
        'D318': 'quest_closed_ooa_10_56',
        'D319': 'quest_closed_ooa_10_67',
        'D320': 'quest_closed_ooa_10_80',
        'D321': 'quest_closed_ooa_10_83',
        'D322': 'quest_closed_ooa_10_84',
        'D323': 'quest_closed_ooa_10_86',
        'D324': 'quest_closed_ooa_10_93',
        'D325': 'quest_closed_ooa_10_96',
        'D326': 'quest_closed_ooa_10_97',
        'D327': 'quest_closed_ooa_10_98',
        'D328': 'quest_closed_ooa_10_99',
        'D329': 'quest_closed_ooa_20_3',
        'D330': 'quest_closed_ooa_20_9',
        'D331': 'quest_closed_ooa_20_10',
        'D332': 'quest_closed_ooa_20_12',
        'D333': 'quest_closed_ooa_20_14',
        'D334': 'quest_closed_ooa_20_15',
        'D335': 'quest_closed_ooa_20_18',
        'D336': 'quest_closed_ooa_20_20',
        'D337': 'quest_closed_ooa_20_25',
        'D338': 'quest_closed_ooa_20_28',
        'D339': 'quest_closed_ooa_20_30',
        'D340': 'quest_closed_ooa_20_37',
        'D341': 'quest_closed_ooa_20_45',
        'D342': 'quest_closed_ooa_20_48',
        'D343': 'quest_closed_ooa_20_50',
        'D344': 'quest_closed_ooa_20_52',
        'D345': 'quest_closed_ooa_20_53',
        'D346': 'quest_closed_ooa_20_55',
        'D347': 'quest_closed_ooa_20_56',
        'D348': 'quest_closed_ooa_20_58',
        'D349': 'quest_closed_ooa_20_62',
        'D350': 'quest_closed_ooa_20_65',
        'D351': 'quest_closed_ooa_20_67',
        'D352': 'quest_closed_ooa_20_71',
        'D353': 'quest_closed_ooa_20_72',
        'D354': 'quest_closed_ooa_20_73',
        'D355': 'quest_closed_ooa_20_74',
        'D356': 'quest_closed_ooa_20_75',
        'D357': 'quest_closed_ooa_20_76',
        'D358': 'quest_closed_ooa_20_78',
        'D359': 'quest_closed_ooa_20_79',
        'D360': 'quest_closed_ooa_20_82',
        'D361': 'quest_closed_ooa_20_85',
        'D362': 'quest_closed_ooa_20_86',
        'D363': 'quest_closed_ooa_20_94',
        'D364': 'quest_closed_ooa_20_95',
        'D365': 'quest_closed_ooa_20_96',
        'D366': 'quest_closed_ooa_20_98',
        'D367': 'quest_closed_ooa_40_3',
        'D368': 'quest_closed_ooa_40_4',
        'D369': 'quest_closed_ooa_40_10',
        'D370': 'quest_closed_ooa_40_11',
        'D371': 'quest_closed_ooa_40_14',
        'D372': 'quest_closed_ooa_40_17',
        'D373': 'quest_closed_ooa_40_20',
        'D374': 'quest_closed_ooa_40_22',
        'D375': 'quest_closed_ooa_40_23',
        'D376': 'quest_closed_ooa_40_24',
        'D377': 'quest_closed_ooa_40_28',
        'D378': 'quest_closed_ooa_40_29',
        'D379': 'quest_closed_ooa_40_31',
        'D380': 'quest_closed_ooa_40_32',
        'D381': 'quest_closed_ooa_40_34',
        'D382': 'quest_closed_ooa_40_39',
        'D383': 'quest_closed_ooa_40_40',
        'D384': 'quest_closed_ooa_40_41',
        'D385': 'quest_closed_ooa_40_48',
        'D386': 'quest_closed_ooa_40_49',
        'D387': 'quest_closed_ooa_40_60',
        'D388': 'quest_closed_ooa_40_63',
        'D389': 'quest_closed_ooa_40_66',
        'D390': 'quest_closed_ooa_40_67',
        'D391': 'quest_closed_ooa_40_71',
        'D392': 'quest_closed_ooa_40_74',
        'D393': 'quest_closed_ooa_40_76',
        'D394': 'quest_closed_ooa_40_81',
        'D395': 'quest_closed_ooa_40_83',
        'D396': 'quest_closed_ooa_40_86',
        'D397': 'quest_closed_ooa_40_89',
        'D398': 'quest_closed_ooa_40_94',
        'D399': 'quest_closed_ooa_40_96',
        'D401': 'quest_closed_ooa_10_3',
        'D402': 'quest_closed_ooa_10_4',
        'D403': 'quest_closed_ooa_10_6',
        'D404': 'quest_closed_ooa_10_10',
        'D405': 'quest_closed_ooa_10_12',
        'D406': 'quest_closed_ooa_10_14',
        'D407': 'quest_closed_ooa_10_16',
        'D408': 'quest_closed_ooa_10_22',
        'D409': 'quest_closed_ooa_10_26',
        'D410': 'quest_closed_ooa_10_27',
        'D411': 'quest_closed_ooa_10_29',
        'D412': 'quest_closed_ooa_10_33',
        'D413': 'quest_closed_ooa_10_40',
        'D414': 'quest_closed_ooa_10_42',
        'D415': 'quest_closed_ooa_10_44',
        'D416': 'quest_closed_ooa_10_47',
        'D417': 'quest_closed_ooa_10_48',
        'D418': 'quest_closed_ooa_10_53',
        'D419': 'quest_closed_ooa_10_54',
        'D420': 'quest_closed_ooa_10_55',
        'D421': 'quest_closed_ooa_10_58',
        'D422': 'quest_closed_ooa_10_59',
        'D423': 'quest_closed_ooa_10_60',
        'D424': 'quest_closed_ooa_10_63',
        'D425': 'quest_closed_ooa_10_66',
        'D426': 'quest_closed_ooa_10_69',
        'D427': 'quest_closed_ooa_10_70',
        'D428': 'quest_closed_ooa_10_72',
        'D429': 'quest_closed_ooa_10_73',
        'D430': 'quest_closed_ooa_10_75',
        'D431': 'quest_closed_ooa_10_76',
        'D432': 'quest_closed_ooa_10_78',
        'D433': 'quest_closed_ooa_10_90',
        'D434': 'quest_closed_ooa_10_92',
        'D435': 'quest_closed_ooa_10_95',
        'D436': 'quest_closed_ooa_20_0',
        'D437': 'quest_closed_ooa_20_8',
        'D438': 'quest_closed_ooa_20_13',
        'D439': 'quest_closed_ooa_20_16',
        'D440': 'quest_closed_ooa_20_21',
        'D441': 'quest_closed_ooa_20_23',
        'D442': 'quest_closed_ooa_20_24',
        'D443': 'quest_closed_ooa_20_26',
        'D444': 'quest_closed_ooa_20_29',
        'D445': 'quest_closed_ooa_20_32',
        'D446': 'quest_closed_ooa_20_34',
        'D447': 'quest_closed_ooa_20_39',
        'D448': 'quest_closed_ooa_20_40',
        'D449': 'quest_closed_ooa_20_41',
        'D450': 'quest_closed_ooa_20_42',
        'D451': 'quest_closed_ooa_20_43',
        'D452': 'quest_closed_ooa_20_44',
        'D453': 'quest_closed_ooa_20_46',
        'D454': 'quest_closed_ooa_20_47',
        'D455': 'quest_closed_ooa_20_49',
        'D456': 'quest_closed_ooa_20_57',
        'D457': 'quest_closed_ooa_20_60',
        'D458': 'quest_closed_ooa_20_61',
        'D459': 'quest_closed_ooa_20_69',
        'D460': 'quest_closed_ooa_20_77',
        'D461': 'quest_closed_ooa_20_81',
        'D462': 'quest_closed_ooa_20_87',
        'D463': 'quest_closed_ooa_20_92',
        'D464': 'quest_closed_ooa_40_0',
        'D465': 'quest_closed_ooa_40_2',
        'D466': 'quest_closed_ooa_40_6',
        'D467': 'quest_closed_ooa_40_7',
        'D468': 'quest_closed_ooa_40_8',
        'D469': 'quest_closed_ooa_40_12',
        'D470': 'quest_closed_ooa_40_13',
        'D471': 'quest_closed_ooa_40_16',
        'D472': 'quest_closed_ooa_40_19',
        'D473': 'quest_closed_ooa_40_26',
        'D474': 'quest_closed_ooa_40_33',
        'D475': 'quest_closed_ooa_40_36',
        'D476': 'quest_closed_ooa_40_37',
        'D477': 'quest_closed_ooa_40_44',
        'D478': 'quest_closed_ooa_40_45',
        'D479': 'quest_closed_ooa_40_47',
        'D480': 'quest_closed_ooa_40_50',
        'D481': 'quest_closed_ooa_40_51',
        'D482': 'quest_closed_ooa_40_54',
        'D483': 'quest_closed_ooa_40_56',
        'D484': 'quest_closed_ooa_40_58',
        'D485': 'quest_closed_ooa_40_59',
        'D486': 'quest_closed_ooa_40_61',
        'D487': 'quest_closed_ooa_40_64',
        'D488': 'quest_closed_ooa_40_68',
        'D489': 'quest_closed_ooa_40_69',
        'D490': 'quest_closed_ooa_40_70',
        'D491': 'quest_closed_ooa_40_77',
        'D492': 'quest_closed_ooa_40_78',
        'D493': 'quest_closed_ooa_40_79',
        'D494': 'quest_closed_ooa_40_84',
        'D495': 'quest_closed_ooa_40_85',
        'D496': 'quest_closed_ooa_40_88',
        'D497': 'quest_closed_ooa_40_93',
        'D498': 'quest_closed_ooa_40_97',
        'D499': 'quest_closed_ooa_40_99'
    }

    oot_open_quest_dict = {
        'O101': 'quest_open_oot_10_6',
        'O102': 'quest_open_oot_10_9',
        'O103': 'quest_open_oot_10_11',
        'O104': 'quest_open_oot_10_16',
        'O105': 'quest_open_oot_10_17',
        'O106': 'quest_open_oot_10_18',
        'O107': 'quest_open_oot_10_24',
        'O108': 'quest_open_oot_10_25',
        'O109': 'quest_open_oot_10_26',
        'O110': 'quest_open_oot_10_27',
        'O111': 'quest_open_oot_10_28',
        'O112': 'quest_open_oot_10_30',
        'O113': 'quest_open_oot_10_32',
        'O114': 'quest_open_oot_10_33',
        'O115': 'quest_open_oot_10_37',
        'O116': 'quest_open_oot_10_47',
        'O117': 'quest_open_oot_10_48',
        'O118': 'quest_open_oot_10_49',
        'O119': 'quest_open_oot_10_50',
        'O120': 'quest_open_oot_10_53',
        'O121': 'quest_open_oot_10_54',
        'O122': 'quest_open_oot_10_61',
        'O123': 'quest_open_oot_10_62',
        'O124': 'quest_open_oot_10_64',
        'O125': 'quest_open_oot_10_70',
        'O126': 'quest_open_oot_10_72',
        'O127': 'quest_open_oot_10_73',
        'O128': 'quest_open_oot_10_82',
        'O129': 'quest_open_oot_10_83',
        'O130': 'quest_open_oot_10_86',
        'O131': 'quest_open_oot_10_87',
        'O132': 'quest_open_oot_10_94',
        'O133': 'quest_open_oot_10_98',
        'O134': 'quest_open_oot_20_3',
        'O135': 'quest_open_oot_20_4',
        'O136': 'quest_open_oot_20_11',
        'O137': 'quest_open_oot_20_12',
        'O138': 'quest_open_oot_20_16',
        'O139': 'quest_open_oot_20_20',
        'O140': 'quest_open_oot_20_21',
        'O141': 'quest_open_oot_20_24',
        'O142': 'quest_open_oot_20_30',
        'O143': 'quest_open_oot_20_34',
        'O144': 'quest_open_oot_20_35',
        'O145': 'quest_open_oot_20_37',
        'O146': 'quest_open_oot_20_40',
        'O147': 'quest_open_oot_20_43',
        'O148': 'quest_open_oot_20_46',
        'O149': 'quest_open_oot_20_47',
        'O150': 'quest_open_oot_20_55',
        'O151': 'quest_open_oot_20_60',
        'O152': 'quest_open_oot_20_63',
        'O153': 'quest_open_oot_20_64',
        'O154': 'quest_open_oot_20_66',
        'O155': 'quest_open_oot_20_67',
        'O156': 'quest_open_oot_20_70',
        'O157': 'quest_open_oot_20_71',
        'O158': 'quest_open_oot_20_76',
        'O159': 'quest_open_oot_20_78',
        'O160': 'quest_open_oot_20_82',
        'O161': 'quest_open_oot_20_83',
        'O162': 'quest_open_oot_20_84',
        'O163': 'quest_open_oot_20_85',
        'O164': 'quest_open_oot_20_90',
        'O165': 'quest_open_oot_20_91',
        'O166': 'quest_open_oot_20_93',
        'O167': 'quest_open_oot_20_94',
        'O168': 'quest_open_oot_20_95',
        'O169': 'quest_open_oot_20_99',
        'O170': 'quest_open_oot_40_0',
        'O171': 'quest_open_oot_40_2',
        'O172': 'quest_open_oot_40_4',
        'O173': 'quest_open_oot_40_10',
        'O174': 'quest_open_oot_40_12',
        'O175': 'quest_open_oot_40_14',
        'O176': 'quest_open_oot_40_19',
        'O177': 'quest_open_oot_40_23',
        'O178': 'quest_open_oot_40_26',
        'O179': 'quest_open_oot_40_28',
        'O180': 'quest_open_oot_40_41',
        'O181': 'quest_open_oot_40_42',
        'O182': 'quest_open_oot_40_46',
        'O183': 'quest_open_oot_40_51',
        'O184': 'quest_open_oot_40_52',
        'O185': 'quest_open_oot_40_65',
        'O186': 'quest_open_oot_40_68',
        'O187': 'quest_open_oot_40_71',
        'O188': 'quest_open_oot_40_72',
        'O189': 'quest_open_oot_40_73',
        'O190': 'quest_open_oot_40_74',
        'O191': 'quest_open_oot_40_78',
        'O192': 'quest_open_oot_40_79',
        'O193': 'quest_open_oot_40_80',
        'O194': 'quest_open_oot_40_84',
        'O195': 'quest_open_oot_40_89',
        'O196': 'quest_open_oot_40_92',
        'O197': 'quest_open_oot_40_95',
        'O198': 'quest_open_oot_40_98',
        'O199': 'quest_open_oot_40_99',
        'O201': 'quest_open_oot_10_0',
        'O202': 'quest_open_oot_10_3',
        'O203': 'quest_open_oot_10_7',
        'O204': 'quest_open_oot_10_8',
        'O205': 'quest_open_oot_10_10',
        'O206': 'quest_open_oot_10_13',
        'O207': 'quest_open_oot_10_14',
        'O208': 'quest_open_oot_10_15',
        'O209': 'quest_open_oot_10_20',
        'O210': 'quest_open_oot_10_22',
        'O211': 'quest_open_oot_10_29',
        'O212': 'quest_open_oot_10_34',
        'O213': 'quest_open_oot_10_35',
        'O214': 'quest_open_oot_10_38',
        'O215': 'quest_open_oot_10_40',
        'O216': 'quest_open_oot_10_42',
        'O217': 'quest_open_oot_10_45',
        'O218': 'quest_open_oot_10_51',
        'O219': 'quest_open_oot_10_52',
        'O220': 'quest_open_oot_10_59',
        'O221': 'quest_open_oot_10_66',
        'O222': 'quest_open_oot_10_67',
        'O223': 'quest_open_oot_10_69',
        'O224': 'quest_open_oot_10_71',
        'O225': 'quest_open_oot_10_75',
        'O226': 'quest_open_oot_10_78',
        'O227': 'quest_open_oot_10_81',
        'O228': 'quest_open_oot_10_85',
        'O229': 'quest_open_oot_10_88',
        'O230': 'quest_open_oot_10_92',
        'O231': 'quest_open_oot_10_95',
        'O232': 'quest_open_oot_10_96',
        'O233': 'quest_open_oot_20_6',
        'O234': 'quest_open_oot_20_7',
        'O235': 'quest_open_oot_20_9',
        'O236': 'quest_open_oot_20_10',
        'O237': 'quest_open_oot_20_17',
        'O238': 'quest_open_oot_20_18',
        'O239': 'quest_open_oot_20_22',
        'O240': 'quest_open_oot_20_23',
        'O241': 'quest_open_oot_20_26',
        'O242': 'quest_open_oot_20_27',
        'O243': 'quest_open_oot_20_28',
        'O244': 'quest_open_oot_20_29',
        'O245': 'quest_open_oot_20_31',
        'O246': 'quest_open_oot_20_32',
        'O247': 'quest_open_oot_20_36',
        'O248': 'quest_open_oot_20_39',
        'O249': 'quest_open_oot_20_42',
        'O250': 'quest_open_oot_20_44',
        'O251': 'quest_open_oot_20_49',
        'O252': 'quest_open_oot_20_56',
        'O253': 'quest_open_oot_20_57',
        'O254': 'quest_open_oot_20_59',
        'O255': 'quest_open_oot_20_62',
        'O256': 'quest_open_oot_20_72',
        'O257': 'quest_open_oot_20_74',
        'O258': 'quest_open_oot_20_75',
        'O259': 'quest_open_oot_20_80',
        'O260': 'quest_open_oot_20_87',
        'O261': 'quest_open_oot_20_89',
        'O262': 'quest_open_oot_20_92',
        'O263': 'quest_open_oot_20_96',
        'O264': 'quest_open_oot_20_97',
        'O265': 'quest_open_oot_40_3',
        'O266': 'quest_open_oot_40_5',
        'O267': 'quest_open_oot_40_6',
        'O268': 'quest_open_oot_40_15',
        'O269': 'quest_open_oot_40_16',
        'O270': 'quest_open_oot_40_17',
        'O271': 'quest_open_oot_40_21',
        'O272': 'quest_open_oot_40_22',
        'O273': 'quest_open_oot_40_24',
        'O274': 'quest_open_oot_40_29',
        'O275': 'quest_open_oot_40_30',
        'O276': 'quest_open_oot_40_35',
        'O277': 'quest_open_oot_40_36',
        'O278': 'quest_open_oot_40_37',
        'O279': 'quest_open_oot_40_38',
        'O280': 'quest_open_oot_40_40',
        'O281': 'quest_open_oot_40_43',
        'O282': 'quest_open_oot_40_45',
        'O283': 'quest_open_oot_40_47',
        'O284': 'quest_open_oot_40_55',
        'O285': 'quest_open_oot_40_57',
        'O286': 'quest_open_oot_40_58',
        'O287': 'quest_open_oot_40_59',
        'O288': 'quest_open_oot_40_61',
        'O289': 'quest_open_oot_40_62',
        'O290': 'quest_open_oot_40_63',
        'O291': 'quest_open_oot_40_69',
        'O292': 'quest_open_oot_40_76',
        'O293': 'quest_open_oot_40_82',
        'O294': 'quest_open_oot_40_83',
        'O295': 'quest_open_oot_40_85',
        'O296': 'quest_open_oot_40_90',
        'O297': 'quest_open_oot_40_91',
        'O298': 'quest_open_oot_40_93',
        'O299': 'quest_open_oot_40_97'
    }
    oot_closed_quest_dict = {
        'O301': 'quest_closed_oot_10_6',
        'O302': 'quest_closed_oot_10_9',
        'O303': 'quest_closed_oot_10_10',
        'O304': 'quest_closed_oot_10_16',
        'O305': 'quest_closed_oot_10_18',
        'O306': 'quest_closed_oot_10_21',
        'O307': 'quest_closed_oot_10_22',
        'O308': 'quest_closed_oot_10_24',
        'O309': 'quest_closed_oot_10_26',
        'O310': 'quest_closed_oot_10_30',
        'O311': 'quest_closed_oot_10_36',
        'O312': 'quest_closed_oot_10_37',
        'O313': 'quest_closed_oot_10_38',
        'O314': 'quest_closed_oot_10_43',
        'O315': 'quest_closed_oot_10_45',
        'O316': 'quest_closed_oot_10_47',
        'O317': 'quest_closed_oot_10_49',
        'O318': 'quest_closed_oot_10_50',
        'O319': 'quest_closed_oot_10_59',
        'O320': 'quest_closed_oot_10_61',
        'O321': 'quest_closed_oot_10_64',
        'O322': 'quest_closed_oot_10_74',
        'O323': 'quest_closed_oot_10_75',
        'O324': 'quest_closed_oot_10_78',
        'O325': 'quest_closed_oot_10_84',
        'O326': 'quest_closed_oot_10_93',
        'O327': 'quest_closed_oot_10_94',
        'O328': 'quest_closed_oot_10_96',
        'O329': 'quest_closed_oot_20_0',
        'O330': 'quest_closed_oot_20_1',
        'O331': 'quest_closed_oot_20_3',
        'O332': 'quest_closed_oot_20_7',
        'O333': 'quest_closed_oot_20_8',
        'O334': 'quest_closed_oot_20_11',
        'O335': 'quest_closed_oot_20_13',
        'O336': 'quest_closed_oot_20_14',
        'O337': 'quest_closed_oot_20_16',
        'O338': 'quest_closed_oot_20_17',
        'O339': 'quest_closed_oot_20_18',
        'O340': 'quest_closed_oot_20_19',
        'O341': 'quest_closed_oot_20_27',
        'O342': 'quest_closed_oot_20_30',
        'O343': 'quest_closed_oot_20_36',
        'O344': 'quest_closed_oot_20_37',
        'O345': 'quest_closed_oot_20_40',
        'O346': 'quest_closed_oot_20_41',
        'O347': 'quest_closed_oot_20_44',
        'O348': 'quest_closed_oot_20_45',
        'O349': 'quest_closed_oot_20_47',
        'O350': 'quest_closed_oot_20_51',
        'O351': 'quest_closed_oot_20_54',
        'O352': 'quest_closed_oot_20_59',
        'O353': 'quest_closed_oot_20_60',
        'O354': 'quest_closed_oot_20_62',
        'O355': 'quest_closed_oot_20_63',
        'O356': 'quest_closed_oot_20_79',
        'O357': 'quest_closed_oot_20_80',
        'O358': 'quest_closed_oot_20_81',
        'O359': 'quest_closed_oot_20_82',
        'O360': 'quest_closed_oot_20_84',
        'O361': 'quest_closed_oot_20_85',
        'O362': 'quest_closed_oot_20_90',
        'O363': 'quest_closed_oot_20_91',
        'O364': 'quest_closed_oot_20_97',
        'O365': 'quest_closed_oot_20_98',
        'O366': 'quest_closed_oot_40_8',
        'O367': 'quest_closed_oot_40_11',
        'O368': 'quest_closed_oot_40_12',
        'O369': 'quest_closed_oot_40_15',
        'O370': 'quest_closed_oot_40_16',
        'O371': 'quest_closed_oot_40_17',
        'O372': 'quest_closed_oot_40_18',
        'O373': 'quest_closed_oot_40_20',
        'O374': 'quest_closed_oot_40_21',
        'O375': 'quest_closed_oot_40_24',
        'O376': 'quest_closed_oot_40_25',
        'O377': 'quest_closed_oot_40_34',
        'O378': 'quest_closed_oot_40_35',
        'O379': 'quest_closed_oot_40_38',
        'O380': 'quest_closed_oot_40_45',
        'O381': 'quest_closed_oot_40_51',
        'O382': 'quest_closed_oot_40_56',
        'O383': 'quest_closed_oot_40_63',
        'O384': 'quest_closed_oot_40_65',
        'O385': 'quest_closed_oot_40_68',
        'O386': 'quest_closed_oot_40_73',
        'O387': 'quest_closed_oot_40_77',
        'O388': 'quest_closed_oot_40_78',
        'O389': 'quest_closed_oot_40_81',
        'O390': 'quest_closed_oot_40_82',
        'O391': 'quest_closed_oot_40_83',
        'O392': 'quest_closed_oot_40_84',
        'O393': 'quest_closed_oot_40_85',
        'O394': 'quest_closed_oot_40_87',
        'O395': 'quest_closed_oot_40_91',
        'O396': 'quest_closed_oot_40_92',
        'O397': 'quest_closed_oot_40_93',
        'O398': 'quest_closed_oot_40_97',
        'O399': 'quest_closed_oot_40_98',
        'O401': 'quest_closed_oot_10_1',
        'O402': 'quest_closed_oot_10_3',
        'O403': 'quest_closed_oot_10_5',
        'O404': 'quest_closed_oot_10_7',
        'O405': 'quest_closed_oot_10_8',
        'O406': 'quest_closed_oot_10_17',
        'O407': 'quest_closed_oot_10_19',
        'O408': 'quest_closed_oot_10_20',
        'O409': 'quest_closed_oot_10_25',
        'O410': 'quest_closed_oot_10_27',
        'O411': 'quest_closed_oot_10_31',
        'O412': 'quest_closed_oot_10_34',
        'O413': 'quest_closed_oot_10_41',
        'O414': 'quest_closed_oot_10_42',
        'O415': 'quest_closed_oot_10_46',
        'O416': 'quest_closed_oot_10_48',
        'O417': 'quest_closed_oot_10_51',
        'O418': 'quest_closed_oot_10_53',
        'O419': 'quest_closed_oot_10_56',
        'O420': 'quest_closed_oot_10_58',
        'O421': 'quest_closed_oot_10_60',
        'O422': 'quest_closed_oot_10_62',
        'O423': 'quest_closed_oot_10_63',
        'O424': 'quest_closed_oot_10_65',
        'O425': 'quest_closed_oot_10_68',
        'O426': 'quest_closed_oot_10_69',
        'O427': 'quest_closed_oot_10_70',
        'O428': 'quest_closed_oot_10_71',
        'O429': 'quest_closed_oot_10_72',
        'O430': 'quest_closed_oot_10_77',
        'O431': 'quest_closed_oot_10_80',
        'O432': 'quest_closed_oot_10_82',
        'O433': 'quest_closed_oot_10_86',
        'O434': 'quest_closed_oot_10_87',
        'O435': 'quest_closed_oot_10_95',
        'O436': 'quest_closed_oot_10_99',
        'O437': 'quest_closed_oot_20_2',
        'O438': 'quest_closed_oot_20_9',
        'O439': 'quest_closed_oot_20_10',
        'O440': 'quest_closed_oot_20_12',
        'O441': 'quest_closed_oot_20_15',
        'O442': 'quest_closed_oot_20_22',
        'O443': 'quest_closed_oot_20_25',
        'O444': 'quest_closed_oot_20_26',
        'O445': 'quest_closed_oot_20_28',
        'O446': 'quest_closed_oot_20_29',
        'O447': 'quest_closed_oot_20_33',
        'O448': 'quest_closed_oot_20_38',
        'O449': 'quest_closed_oot_20_39',
        'O450': 'quest_closed_oot_20_42',
        'O451': 'quest_closed_oot_20_48',
        'O452': 'quest_closed_oot_20_49',
        'O453': 'quest_closed_oot_20_57',
        'O454': 'quest_closed_oot_20_65',
        'O455': 'quest_closed_oot_20_66',
        'O456': 'quest_closed_oot_20_67',
        'O457': 'quest_closed_oot_20_69',
        'O458': 'quest_closed_oot_20_70',
        'O459': 'quest_closed_oot_20_72',
        'O460': 'quest_closed_oot_20_74',
        'O461': 'quest_closed_oot_20_75',
        'O462': 'quest_closed_oot_20_76',
        'O463': 'quest_closed_oot_20_77',
        'O464': 'quest_closed_oot_20_83',
        'O465': 'quest_closed_oot_20_87',
        'O466': 'quest_closed_oot_20_89',
        'O467': 'quest_closed_oot_20_92',
        'O468': 'quest_closed_oot_20_94',
        'O469': 'quest_closed_oot_20_99',
        'O470': 'quest_closed_oot_40_0',
        'O471': 'quest_closed_oot_40_1',
        'O472': 'quest_closed_oot_40_3',
        'O473': 'quest_closed_oot_40_5',
        'O474': 'quest_closed_oot_40_7',
        'O475': 'quest_closed_oot_40_9',
        'O476': 'quest_closed_oot_40_10',
        'O477': 'quest_closed_oot_40_13',
        'O478': 'quest_closed_oot_40_19',
        'O479': 'quest_closed_oot_40_22',
        'O480': 'quest_closed_oot_40_27',
        'O481': 'quest_closed_oot_40_31',
        'O482': 'quest_closed_oot_40_33',
        'O483': 'quest_closed_oot_40_37',
        'O484': 'quest_closed_oot_40_42',
        'O485': 'quest_closed_oot_40_43',
        'O486': 'quest_closed_oot_40_48',
        'O487': 'quest_closed_oot_40_50',
        'O488': 'quest_closed_oot_40_52',
        'O489': 'quest_closed_oot_40_53',
        'O490': 'quest_closed_oot_40_54',
        'O491': 'quest_closed_oot_40_58',
        'O492': 'quest_closed_oot_40_60',
        'O493': 'quest_closed_oot_40_61',
        'O494': 'quest_closed_oot_40_62',
        'O495': 'quest_closed_oot_40_67',
        'O496': 'quest_closed_oot_40_71',
        'O497': 'quest_closed_oot_40_88',
        'O498': 'quest_closed_oot_40_89',
        'O499': 'quest_closed_oot_40_99'
    }

    clu_open_quest_dict = {
        'C101': 'quest2_open_clu_10_2_2',
        'C102': 'quest2_open_clu_10_5_3',
        'C103': 'quest2_open_clu_10_11_4',
        'C104': 'quest2_open_clu_10_15_4',
        'C105': 'quest2_open_clu_10_20_4',
        'C106': 'quest2_open_clu_10_30_4',
        'C107': 'quest2_open_clu_10_36_4',
        'C108': 'quest2_open_clu_10_37_4',
        'C109': 'quest2_open_clu_10_39_3',
        'C110': 'quest2_open_clu_10_43_3',
        'C111': 'quest2_open_clu_10_45_4',
        'C112': 'quest2_open_clu_10_50_3',
        'C113': 'quest2_open_clu_10_52_3',
        'C114': 'quest2_open_clu_10_54_3',
        'C115': 'quest2_open_clu_10_59_4',
        'C116': 'quest2_open_clu_10_60_4',
        'C117': 'quest2_open_clu_10_64_2',
        'C118': 'quest2_open_clu_10_70_2',
        'C119': 'quest2_open_clu_10_74_3',
        'C120': 'quest2_open_clu_10_75_2',
        'C121': 'quest2_open_clu_10_76_3',
        'C122': 'quest2_open_clu_10_79_2',
        'C123': 'quest2_open_clu_10_82_4',
        'C124': 'quest2_open_clu_10_83_2',
        'C125': 'quest2_open_clu_10_87_3',
        'C126': 'quest2_open_clu_10_94_4',
        'C127': 'quest2_open_clu_10_96_4',
        'C128': 'quest2_open_clu_20_0_2',
        'C129': 'quest2_open_clu_20_3_3',
        'C130': 'quest2_open_clu_20_6_3',
        'C131': 'quest2_open_clu_20_8_4',
        'C132': 'quest2_open_clu_20_11_2',
        'C133': 'quest2_open_clu_20_19_2',
        'C134': 'quest2_open_clu_20_21_2',
        'C135': 'quest2_open_clu_20_28_2',
        'C136': 'quest2_open_clu_20_29_4',
        'C137': 'quest2_open_clu_20_31_2',
        'C138': 'quest2_open_clu_20_32_4',
        'C139': 'quest2_open_clu_20_33_3',
        'C140': 'quest2_open_clu_20_35_4',
        'C141': 'quest2_open_clu_20_36_2',
        'C142': 'quest2_open_clu_20_39_4',
        'C143': 'quest2_open_clu_20_40_2',
        'C144': 'quest2_open_clu_20_42_2',
        'C145': 'quest2_open_clu_20_46_2',
        'C146': 'quest2_open_clu_20_48_3',
        'C147': 'quest2_open_clu_20_50_2',
        'C148': 'quest2_open_clu_20_53_4',
        'C149': 'quest2_open_clu_20_57_4',
        'C150': 'quest2_open_clu_20_58_3',
        'C151': 'quest2_open_clu_20_61_2',
        'C152': 'quest2_open_clu_20_62_3',
        'C153': 'quest2_open_clu_20_68_4',
        'C154': 'quest2_open_clu_20_70_4',
        'C155': 'quest2_open_clu_20_71_2',
        'C156': 'quest2_open_clu_20_76_3',
        'C157': 'quest2_open_clu_20_78_3',
        'C158': 'quest2_open_clu_20_80_3',
        'C159': 'quest2_open_clu_20_82_4',
        'C160': 'quest2_open_clu_20_84_4',
        'C161': 'quest2_open_clu_20_87_2',
        'C162': 'quest2_open_clu_20_89_2',
        'C163': 'quest2_open_clu_20_96_4',
        'C164': 'quest2_open_clu_20_98_2',
        'C165': 'quest2_open_clu_40_0_4',
        'C166': 'quest2_open_clu_40_5_4',
        'C167': 'quest2_open_clu_40_7_4',
        'C168': 'quest2_open_clu_40_12_3',
        'C169': 'quest2_open_clu_40_13_4',
        'C170': 'quest2_open_clu_40_17_3',
        'C171': 'quest2_open_clu_40_23_4',
        'C172': 'quest2_open_clu_40_29_2',
        'C173': 'quest2_open_clu_40_33_2',
        'C174': 'quest2_open_clu_40_34_4',
        'C175': 'quest2_open_clu_40_36_2',
        'C176': 'quest2_open_clu_40_39_2',
        'C177': 'quest2_open_clu_40_43_2',
        'C178': 'quest2_open_clu_40_46_4',
        'C179': 'quest2_open_clu_40_50_4',
        'C180': 'quest2_open_clu_40_53_4',
        'C181': 'quest2_open_clu_40_54_2',
        'C182': 'quest2_open_clu_40_55_3',
        'C183': 'quest2_open_clu_40_61_4',
        'C184': 'quest2_open_clu_40_65_3',
        'C185': 'quest2_open_clu_40_66_2',
        'C186': 'quest2_open_clu_40_67_4',
        'C187': 'quest2_open_clu_40_72_3',
        'C188': 'quest2_open_clu_40_74_2',
        'C189': 'quest2_open_clu_40_75_3',
        'C190': 'quest2_open_clu_40_78_4',
        'C191': 'quest2_open_clu_40_79_3',
        'C192': 'quest2_open_clu_40_80_3',
        'C193': 'quest2_open_clu_40_81_2',
        'C194': 'quest2_open_clu_40_82_2',
        'C195': 'quest2_open_clu_40_84_3',
        'C196': 'quest2_open_clu_40_88_3',
        'C197': 'quest2_open_clu_40_92_2',
        'C198': 'quest2_open_clu_40_95_3',
        'C199': 'quest2_open_clu_40_98_2',
        'C201': 'quest1_open_clu_10_0_3',
        'C202': 'quest1_open_clu_10_2_3',
        'C203': 'quest1_open_clu_10_3_3',
        'C204': 'quest1_open_clu_10_5_3',
        'C205': 'quest1_open_clu_10_13_4',
        'C206': 'quest1_open_clu_10_14_4',
        'C207': 'quest1_open_clu_10_15_4',
        'C208': 'quest1_open_clu_10_21_3',
        'C209': 'quest1_open_clu_10_28_4',
        'C210': 'quest1_open_clu_10_29_4',
        'C211': 'quest1_open_clu_10_31_3',
        'C212': 'quest1_open_clu_10_37_2',
        'C213': 'quest1_open_clu_10_39_3',
        'C214': 'quest1_open_clu_10_45_2',
        'C215': 'quest1_open_clu_10_47_4',
        'C216': 'quest1_open_clu_10_51_4',
        'C217': 'quest1_open_clu_10_54_2',
        'C218': 'quest1_open_clu_10_55_3',
        'C219': 'quest1_open_clu_10_62_3',
        'C220': 'quest1_open_clu_10_64_2',
        'C221': 'quest1_open_clu_10_65_2',
        'C222': 'quest1_open_clu_10_66_3',
        'C223': 'quest1_open_clu_10_67_4',
        'C224': 'quest1_open_clu_10_68_2',
        'C225': 'quest1_open_clu_10_71_3',
        'C226': 'quest1_open_clu_10_72_4',
        'C227': 'quest1_open_clu_10_73_2',
        'C228': 'quest1_open_clu_10_81_2',
        'C229': 'quest1_open_clu_10_82_2',
        'C230': 'quest1_open_clu_10_84_2',
        'C231': 'quest1_open_clu_10_86_2',
        'C232': 'quest1_open_clu_10_94_2',
        'C233': 'quest1_open_clu_10_102_2',
        'C234': 'quest1_open_clu_20_1_4',
        'C235': 'quest1_open_clu_20_6_2',
        'C236': 'quest1_open_clu_20_9_4',
        'C237': 'quest1_open_clu_20_13_2',
        'C238': 'quest1_open_clu_20_17_4',
        'C239': 'quest1_open_clu_20_19_4',
        'C240': 'quest1_open_clu_20_24_3',
        'C241': 'quest1_open_clu_20_30_2',
        'C242': 'quest1_open_clu_20_31_2',
        'C243': 'quest1_open_clu_20_33_3',
        'C244': 'quest1_open_clu_20_34_2',
        'C245': 'quest1_open_clu_20_40_2',
        'C246': 'quest1_open_clu_20_42_4',
        'C247': 'quest1_open_clu_20_45_4',
        'C248': 'quest1_open_clu_20_46_4',
        'C249': 'quest1_open_clu_20_49_2',
        'C250': 'quest1_open_clu_20_50_2',
        'C251': 'quest1_open_clu_20_51_2',
        'C252': 'quest1_open_clu_20_54_2',
        'C253': 'quest1_open_clu_20_58_4',
        'C254': 'quest1_open_clu_20_59_4',
        'C255': 'quest1_open_clu_20_70_2',
        'C256': 'quest1_open_clu_20_73_3',
        'C257': 'quest1_open_clu_20_74_3',
        'C258': 'quest1_open_clu_20_75_3',
        'C259': 'quest1_open_clu_20_76_3',
        'C260': 'quest1_open_clu_20_82_2',
        'C261': 'quest1_open_clu_20_85_2',
        'C262': 'quest1_open_clu_20_86_2',
        'C263': 'quest1_open_clu_20_88_3',
        'C264': 'quest1_open_clu_20_97_4',
        'C265': 'quest1_open_clu_20_99_3',
        'C266': 'quest1_open_clu_20_103_3',
        'C267': 'quest1_open_clu_20_104_3',
        'C268': 'quest1_open_clu_40_4_3',
        'C269': 'quest1_open_clu_40_7_2',
        'C270': 'quest1_open_clu_40_15_2',
        'C271': 'quest1_open_clu_40_16_2',
        'C272': 'quest1_open_clu_40_19_2',
        'C273': 'quest1_open_clu_40_22_2',
        'C274': 'quest1_open_clu_40_23_3',
        'C275': 'quest1_open_clu_40_35_2',
        'C276': 'quest1_open_clu_40_39_4',
        'C277': 'quest1_open_clu_40_41_3',
        'C278': 'quest1_open_clu_40_44_4',
        'C279': 'quest1_open_clu_40_48_4',
        'C280': 'quest1_open_clu_40_53_3',
        'C281': 'quest1_open_clu_40_57_2',
        'C282': 'quest1_open_clu_40_61_4',
        'C283': 'quest1_open_clu_40_62_3',
        'C284': 'quest1_open_clu_40_64_2',
        'C285': 'quest1_open_clu_40_70_4',
        'C286': 'quest1_open_clu_40_72_2',
        'C287': 'quest1_open_clu_40_75_2',
        'C288': 'quest1_open_clu_40_79_4',
        'C289': 'quest1_open_clu_40_85_2',
        'C290': 'quest1_open_clu_40_86_2',
        'C291': 'quest1_open_clu_40_90_4',
        'C292': 'quest1_open_clu_40_94_3',
        'C293': 'quest1_open_clu_40_95_4',
        'C294': 'quest1_open_clu_40_96_3',
        'C295': 'quest1_open_clu_40_97_3',
        'C296': 'quest1_open_clu_40_98_4',
        'C297': 'quest1_open_clu_40_103_3',
        'C298': 'quest1_open_clu_40_107_4',
        'C299': 'quest1_open_clu_40_109_3'
    }
    clu_closed_quest_dict = {
        'C301' :'quest1_closed_clu_10_9_4',
        'C302' :'quest1_closed_clu_10_11_3',
        'C303' :'quest1_closed_clu_10_15_3',
        'C304' :'quest1_closed_clu_10_17_3',
        'C305' :'quest1_closed_clu_10_25_2',
        'C306' :'quest1_closed_clu_10_26_2',
        'C307' :'quest1_closed_clu_10_27_2',
        'C308' :'quest1_closed_clu_10_30_2',
        'C309' :'quest1_closed_clu_10_35_2',
        'C310' :'quest1_closed_clu_10_37_3',
        'C311' :'quest1_closed_clu_10_40_3',
        'C312' :'quest1_closed_clu_10_43_2',
        'C313' :'quest1_closed_clu_10_44_4',
        'C314' :'quest1_closed_clu_10_45_3',
        'C315' :'quest1_closed_clu_10_71_2',
        'C316' :'quest1_closed_clu_10_72_2',
        'C317' :'quest1_closed_clu_10_95_2',
        'C318' :'quest1_closed_clu_10_101_2',
        'C319' :'quest1_closed_clu_10_104_3',
        'C320' :'quest1_closed_clu_10_105_3',
        'C321' :'quest1_closed_clu_10_107_4',
        'C322' :'quest1_closed_clu_10_108_2',
        'C323' :'quest1_closed_clu_20_0_2',
        'C324' :'quest1_closed_clu_20_2_2',
        'C325' :'quest1_closed_clu_20_4_3',
        'C326' :'quest1_closed_clu_20_6_2',
        'C327' :'quest1_closed_clu_20_7_3',
        'C328' :'quest1_closed_clu_20_9_4',
        'C329' :'quest1_closed_clu_20_13_4',
        'C330' :'quest1_closed_clu_20_15_4',
        'C331' :'quest1_closed_clu_20_20_2',
        'C332' :'quest1_closed_clu_20_25_3',
        'C333' :'quest1_closed_clu_20_28_2',
        'C334' :'quest1_closed_clu_20_34_2',
        'C335' :'quest1_closed_clu_20_37_4',
        'C336' :'quest1_closed_clu_20_38_2',
        'C337' :'quest1_closed_clu_20_39_3',
        'C338' :'quest1_closed_clu_20_44_4',
        'C339' :'quest1_closed_clu_20_46_3',
        'C340' :'quest1_closed_clu_20_51_3',
        'C341' :'quest1_closed_clu_20_53_2',
        'C342' :'quest1_closed_clu_20_56_3',
        'C343' :'quest1_closed_clu_20_63_2',
        'C344' :'quest1_closed_clu_20_67_3',
        'C345' :'quest1_closed_clu_20_70_4',
        'C346' :'quest1_closed_clu_20_78_2',
        'C347' :'quest1_closed_clu_20_89_4',
        'C348' :'quest1_closed_clu_20_93_3',
        'C349' :'quest1_closed_clu_20_97_2',
        'C350' :'quest1_closed_clu_20_99_2',
        'C351' :'quest1_closed_clu_20_100_2',
        'C352' :'quest1_closed_clu_20_103_3',
        'C353' :'quest1_closed_clu_20_104_2',
        'C354' :'quest1_closed_clu_20_107_2',
        'C355' :'quest1_closed_clu_40_0_4',
        'C356' :'quest1_closed_clu_40_10_2',
        'C357' :'quest1_closed_clu_40_12_4',
        'C358' :'quest1_closed_clu_40_13_4',
        'C359' :'quest1_closed_clu_40_15_2',
        'C360' :'quest1_closed_clu_40_16_4',
        'C361' :'quest1_closed_clu_40_18_2',
        'C362' :'quest1_closed_clu_40_19_2',
        'C363' :'quest1_closed_clu_40_22_3',
        'C364' :'quest1_closed_clu_40_26_4',
        'C365' :'quest1_closed_clu_40_28_4',
        'C366' :'quest1_closed_clu_40_29_2',
        'C367' :'quest1_closed_clu_40_34_3',
        'C368' :'quest1_closed_clu_40_35_3',
        'C369' :'quest1_closed_clu_40_37_3',
        'C370' :'quest1_closed_clu_40_41_3',
        'C371' :'quest1_closed_clu_40_44_3',
        'C372' :'quest1_closed_clu_40_47_2',
        'C373' :'quest1_closed_clu_40_48_2',
        'C374' :'quest1_closed_clu_40_49_4',
        'C375' :'quest1_closed_clu_40_52_3',
        'C376' :'quest1_closed_clu_40_54_4',
        'C377' :'quest1_closed_clu_40_58_2',
        'C378' :'quest1_closed_clu_40_63_4',
        'C379' :'quest1_closed_clu_40_65_3',
        'C380' :'quest1_closed_clu_40_66_2',
        'C381' :'quest1_closed_clu_40_68_2',
        'C382' :'quest1_closed_clu_40_70_2',
        'C383' :'quest1_closed_clu_40_71_4',
        'C384' :'quest1_closed_clu_40_75_2',
        'C385' :'quest1_closed_clu_40_80_3',
        'C386' :'quest1_closed_clu_40_85_3',
        'C387' :'quest1_closed_clu_40_88_4',
        'C388' :'quest1_closed_clu_40_90_2',
        'C389' :'quest1_closed_clu_40_91_2',
        'C390' :'quest1_closed_clu_40_94_2',
        'C391' :'quest1_closed_clu_40_96_4',
        'C392' :'quest1_closed_clu_40_97_4',
        'C393' :'quest1_closed_clu_40_99_3',
        'C394' :'quest1_closed_clu_40_100_3',
        'C395' :'quest1_closed_clu_40_101_3',
        'C396' :'quest1_closed_clu_40_102_2',
        'C397' :'quest1_closed_clu_40_103_4',
        'C398' :'quest1_closed_clu_40_105_4',
        'C399' :'quest1_closed_clu_40_109_4',
        'C401': 'quest1_closed_clu_10_2_2',
        'C402': 'quest1_closed_clu_10_7_2',
        'C403': 'quest1_closed_clu_10_8_4',
        'C404': 'quest1_closed_clu_10_10_4',
        'C405': 'quest1_closed_clu_10_12_3',
        'C406': 'quest1_closed_clu_10_13_2',
        'C407': 'quest1_closed_clu_10_14_4',
        'C408': 'quest1_closed_clu_10_18_3',
        'C409': 'quest1_closed_clu_10_19_3',
        'C410': 'quest1_closed_clu_10_21_2',
        'C411': 'quest1_closed_clu_10_39_2',
        'C412': 'quest1_closed_clu_10_46_2',
        'C413': 'quest1_closed_clu_10_52_3',
        'C414': 'quest1_closed_clu_10_53_2',
        'C415': 'quest1_closed_clu_10_56_2',
        'C416': 'quest1_closed_clu_10_57_4',
        'C417': 'quest1_closed_clu_10_62_2',
        'C418': 'quest1_closed_clu_10_65_2',
        'C419': 'quest1_closed_clu_10_67_2',
        'C420': 'quest1_closed_clu_10_68_3',
        'C421': 'quest1_closed_clu_10_70_4',
        'C422': 'quest1_closed_clu_10_73_3',
        'C423': 'quest1_closed_clu_10_74_4',
        'C424': 'quest1_closed_clu_10_76_4',
        'C425': 'quest1_closed_clu_10_79_4',
        'C426': 'quest1_closed_clu_10_81_3',
        'C427': 'quest1_closed_clu_10_82_3',
        'C428': 'quest1_closed_clu_10_83_3',
        'C429': 'quest1_closed_clu_10_84_2',
        'C430': 'quest1_closed_clu_10_86_2',
        'C431': 'quest1_closed_clu_10_88_2',
        'C432': 'quest1_closed_clu_10_93_4',
        'C433': 'quest1_closed_clu_10_96_2',
        'C434': 'quest1_closed_clu_20_5_2',
        'C435': 'quest1_closed_clu_20_10_2',
        'C436': 'quest1_closed_clu_20_11_2',
        'C437': 'quest1_closed_clu_20_12_3',
        'C438': 'quest1_closed_clu_20_14_2',
        'C439': 'quest1_closed_clu_20_16_2',
        'C440': 'quest1_closed_clu_20_18_3',
        'C441': 'quest1_closed_clu_20_22_3',
        'C442': 'quest1_closed_clu_20_23_3',
        'C443': 'quest1_closed_clu_20_26_4',
        'C444': 'quest1_closed_clu_20_27_2',
        'C445': 'quest1_closed_clu_20_30_4',
        'C446': 'quest1_closed_clu_20_31_2',
        'C447': 'quest1_closed_clu_20_33_3',
        'C448': 'quest1_closed_clu_20_35_3',
        'C449': 'quest1_closed_clu_20_36_2',
        'C450': 'quest1_closed_clu_20_40_4',
        'C451': 'quest1_closed_clu_20_43_4',
        'C452': 'quest1_closed_clu_20_49_2',
        'C453': 'quest1_closed_clu_20_50_3',
        'C454': 'quest1_closed_clu_20_52_2',
        'C455': 'quest1_closed_clu_20_54_3',
        'C456': 'quest1_closed_clu_20_55_4',
        'C457': 'quest1_closed_clu_20_58_3',
        'C458': 'quest1_closed_clu_20_59_4',
        'C459': 'quest1_closed_clu_20_60_3',
        'C460': 'quest1_closed_clu_20_61_4',
        'C461': 'quest1_closed_clu_20_66_2',
        'C462': 'quest1_closed_clu_20_69_2',
        'C463': 'quest1_closed_clu_20_71_4',
        'C464': 'quest1_closed_clu_20_72_3',
        'C465': 'quest1_closed_clu_20_76_4',
        'C466': 'quest1_closed_clu_20_79_2',
        'C467': 'quest1_closed_clu_20_80_4',
        'C468': 'quest1_closed_clu_20_82_2',
        'C469': 'quest1_closed_clu_20_91_4',
        'C470': 'quest1_closed_clu_20_92_4',
        'C471': 'quest1_closed_clu_20_94_2',
        'C472': 'quest1_closed_clu_20_106_3',
        'C473': 'quest1_closed_clu_20_108_3',
        'C474': 'quest1_closed_clu_20_109_3',
        'C475': 'quest1_closed_clu_40_5_3',
        'C476': 'quest1_closed_clu_40_8_2',
        'C477': 'quest1_closed_clu_40_9_2',
        'C478': 'quest1_closed_clu_40_14_4',
        'C479': 'quest1_closed_clu_40_17_2',
        'C480': 'quest1_closed_clu_40_20_4',
        'C481': 'quest1_closed_clu_40_23_4',
        'C482': 'quest1_closed_clu_40_25_4',
        'C483': 'quest1_closed_clu_40_27_3',
        'C484': 'quest1_closed_clu_40_30_3',
        'C485': 'quest1_closed_clu_40_31_2',
        'C486': 'quest1_closed_clu_40_32_3',
        'C487': 'quest1_closed_clu_40_36_3',
        'C488': 'quest1_closed_clu_40_39_4',
        'C489': 'quest1_closed_clu_40_46_2',
        'C490': 'quest1_closed_clu_40_50_3',
        'C491': 'quest1_closed_clu_40_59_3',
        'C492': 'quest1_closed_clu_40_61_2',
        'C493': 'quest1_closed_clu_40_67_3',
        'C494': 'quest1_closed_clu_40_72_2',
        'C495': 'quest1_closed_clu_40_73_3',
        'C496': 'quest1_closed_clu_40_83_4',
        'C497': 'quest1_closed_clu_40_93_4',
        'C498': 'quest1_closed_clu_40_95_4',
        'C499': 'quest1_closed_clu_40_108_3'
    }

    def __init__(self):
        self._raw_data = pd.read_csv(RAW_INTERVIEWS, encoding="utf-16")

        self.main_interviews = self._set_main_interviews()
        self.all_interviews = self._set_all_interviews()

        self.nea_open_all = self.all_interviews.query('QUESTNNR == "bs-open-SIM"').query('LO07_03 < 3').query('FINISHED == 1')
        self.nea_closed_all = self.all_interviews.query('QUESTNNR == "bs-close-SIM"').query('LO02_03 < 3').query('FINISHED == 1')
        self.far_open_all = self.all_interviews.query('QUESTNNR == "bs-open-DIS"').query('LO17_03 < 3').query('FINISHED == 1')
        self.far_closed_all = self.all_interviews.query('QUESTNNR == "bs-close-DIS"').query('LO12_03 < 3').query('FINISHED == 1')
        self.oot_open_all = self.all_interviews.query('QUESTNNR == "bs-open-OOT"').query('LO27_03 < 3').query('FINISHED == 1')
        self.oot_closed_all = self.all_interviews.query('QUESTNNR == "bs-close-OOT"').query('LO22_03 < 3').query('FINISHED == 1')
        self.clu_open_all = self.all_interviews.query('QUESTNNR == "bs-open-CLU"').query('LO27_03 < 3').query('FINISHED == 1')             # We accidentally saved to the wrong field in the table during the questionnaire, but that's not a problem, should've been L022_03.
        self.clu_closed_all = self.all_interviews.query('QUESTNNR == "bs-close-CLU"').query('LO32_03 < 3').query('FINISHED == 1')

    def _set_main_interviews(self) -> pd.DataFrame:
        """
        Returns the Raw-Data of all _Main Interviews_.

        _Main Interviews_ are all those interviews annotated with "bs-main".
        Those datasets mainly contain:
            - the order of tasks
            - the group of the participant (open/close)
            - Number of runs (Did the participant a double-run? Open->Close or Close->Open?)

        Data is filtered:
            - Questionnaires, which are not finished are discarded.

        :return: Returns the Raw-Data of all "Main" interviews.
        """
        return (self._raw_data
                .query('QUESTNNR == "bs-main"')     # Filter for Main-Interviews only
                .query('FINISHED == 1')             # Use only interviews that were not canceled by the participant
                )

    def _set_all_interviews(self) -> pd.DataFrame:
        """
        Returns the Raw-Data of all valid interviews.

        _Valid Interviews_ are all those interviews which meet the following requirements:
            - The interview is marked as finished
            - There is finished Main Interview associated

        Those datasets mainly contain:
            - Main Interviews:
                - the order of tasks
                - the group of the participant (open/close)
                - Number of runs (Did the participant a double-run? Open->Close or Close->Open?)
            - Task Interviews:
                - Number of Training Rounds
                - Order of Training

                - Question Order
                - Answers per Question
                - Response Times per Question

        Data is filtered:
            - Questionnaires, which are not finished are discarded.
            - Questionnaires, without a linked, valid (determined by ```self.main_interviews```) main interview

        :return: Returns the raw data of all valid interviews
        """
        preproc = self.main_interviews.copy()

        for index, row in self.main_interviews.iterrows():
            current_cases = self._raw_data.query(f'REF == {row["CASE"]}').query('FINISHED == 1')
            preproc = pd.concat([preproc, current_cases])

        return preproc


    ####################################################################################################
    ####################################################################################################
    ##                                                                                                ##
    ##        Preprocessing of Descriptors                                                            ##
    ##                                                                                                ##
    ####################################################################################################
    ####################################################################################################


    def get_suite_info(
            self,
            task: TaskType,
            axis: AxisType
    ) -> Tuple[pd.DataFrame, Dict[str, str]]:
        """
        Returns the question description information for all stimuli in the given task and the given axis.
        Additionally, it returns the mapping of the Survey-Tools-Stimulus-ID to the Stimulus-ID in the database.

        Dataframe contains information per stimulus as described in `./data/ReadMe.md`.

        For example, in case of (task = far, axis=open), this is:
            - id                    (e.g.: quest_closed_ooa_10_0)
            - open                  (always False here)
            - edge                  (0 = No Edge, 1, 2 == Edge)
            - n_points              (10, 20, 40)
            - points                (array of positions along the circle, not sorted)
            - neighborhood_rank     (array of ranks, staring from the query point, not sorted)
            - distances             (array of distances to the query point, not sorted)

        :param: Name of task to retrieve the descriptor for ('nea', 'far', 'oot', 'clu')
        :param: Axis type to retrieve the descriptor for ('open', 'closed')
        :return: DataFrame describing the setup for each stimulus
        """
        if task == 'nea' and axis == 'open':
            dictionary = self.nea_open_quest_dict
            descriptor = NEA_DESCRIPTOR
        elif task == 'nea' and axis == 'closed':
            dictionary = self.nea_closed_quest_dict
            descriptor = NEA_DESCRIPTOR

        elif task == 'far' and axis == 'open':
            dictionary = self.far_open_quest_dict
            descriptor = FAR_DESCRIPTOR
        elif task == 'far' and axis == 'closed':
            dictionary = self.far_closed_quest_dict
            descriptor = FAR_DESCRIPTOR

        elif task == 'oot' and axis == 'open':
            dictionary = self.oot_open_quest_dict
            descriptor = OOT_DESCRIPTOR
        elif task == 'oot' and axis == 'closed':
            dictionary = self.oot_closed_quest_dict
            descriptor = OOT_DESCRIPTOR

        elif task == 'clu' and axis == 'open':
            dictionary = self.clu_open_quest_dict
            descriptor = CLU_DESCRIPTOR
        elif task == 'clu' and axis == 'closed':
            dictionary = self.clu_closed_quest_dict
            descriptor = CLU_DESCRIPTOR

        else:
            raise ValueError('Unknown Task or Axis Type.')

        mask = list(dictionary.values())
        return pd.read_csv(descriptor).query("id == @mask").copy(), dictionary


    ####################################################################################################
    ####################################################################################################
    ##                                                                                                ##
    ##        Preprocessing of Answers                                                                ##
    ##                                                                                                ##
    ####################################################################################################
    ####################################################################################################

    def get_nea_answers(self, axis: AxisType) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Returns two data frames, each containing the answers of the participants on their trials.

        Each Row represents a participant, each column a question. If a participant did not see a stimulus,
        the entry in this cell is NaN, otherwise the ID of the answer point.

        **Example**:
              Question  |  S301  |  S302  |  S303  |  S304  | ....
        Participant-ID -|--------|--------|--------|--------| ....
                    18  |   NaN  |   4.0  |   2.0  |  12.0  | ....
                    15  |   2.0  |   NaN  |   NaN  |   5.0  | ....

        Here, participant with ID 15 only saw S301,  S304, ...

        **Interpretation**:
        Value 2 is the correct answer, value 3 is one point apart, value 4 is two points apart, etc...

        :param axis: Axis type to get the answers for ('open', 'closed')
        :return: Data Frame, containing the answers for T_{NEA}-Questions for the given axis type
        """
        if axis == 'open':
            col_names = 'S1', 'S2'
            data = self.nea_open_all
        elif axis == 'closed':
            col_names = 'S3', 'S4'
            data = self.nea_closed_all
        else:
            raise ValueError('Unknown axis type')

        filter_col = [col for col in data if col.startswith(col_names[0]) or col.startswith(col_names[1])]
        return data[filter_col]

    def get_far_answers(self, axis: AxisType) -> pd.DataFrame:
        """
        Returns a data frame containing the answers of the participants on their trials.

        Each Row represents a participant, each column a question. If a participant did not see a stimulus,
        the entry in this cell is NaN, otherwise the ID of the answer point.

        **Example**:
              Question  |  D101  |  D102  |  D103  |  D104  | ....
        Participant-ID -|--------|--------|--------|--------| ....
                    18  |   NaN  |   4.0  |   2.0  |  12.0  | ....
                    15  |   2.0  |   NaN  |   NaN  |   5.0  | ....

        Here, participant with ID 15 only saw D101,  D104, ...

        **Interpretation**:
        Value 2 is the correct answer, value 3 is one point apart, value 4 is two points apart, etc...

        :param axis: Axis type to get the answers for ('open', 'closed')
        :return: Data Frame, containing the answers for T_{FAR}-Questions for the given axis type
        """
        if axis == 'open':
            col_names = 'D1', 'D2'
            data = self.far_open_all
        elif axis == 'closed':
            col_names = 'D3', 'D4'
            data = self.far_closed_all
        else:
            raise ValueError('Unknown axis type')

        filter_col = [col for col in data if col.startswith(col_names[0]) or col.startswith(col_names[1])]
        answers = data[filter_col]

        # We have to invert the answers by the total number of points in each stimulus.
        # Without inversion, the correct answer for a stimulus with 10 points is _8_,
        # but we want it to be 2. This is what we do here.
        suite_info, descriptor = self.get_suite_info(task='far', axis=axis)

        translator = pd.DataFrame(descriptor.items(), columns=['Q_ID', 'SVG_ID'])
        n_points = translator.merge(suite_info, left_on=['SVG_ID'], right_on=['id'])[['Q_ID', 'n_points']]
        return (answers - n_points.set_index('Q_ID').T.loc['n_points']).apply(np.abs) + 2

    def get_oot_answers(self, axis: AxisType) -> pd.DataFrame:
        """
        Returns a data frame containing the answers of the participants on their trials.

        Each Row represents a participant, each column a question. If a participant did not see a stimulus,
        the entry in this cell is NaN.

        **Example**:
              Question  |  O101  |  O102  |  O103  |  O104  | ....
        Participant-ID -|--------|--------|--------|--------| ....
                    18  |   NaN  |     1  |     0  |      1 | ....
                    15  |     1  |   NaN  |   NaN  |      0 | ....

        Here, participant with ID 15 only saw O101,  O104, ...

        **Interpretation**:
        Value 1 (True) is the correct (nearer) option, value 0 (False) is the incorrect (farther) option

        :param axis: Axis type to get the answers for ('open', 'closed')
        :return: Data Frame, containing the answers for T_{OOT}-Questions for the given axis type
        """
        if axis == 'open':
            col_names = 'O1', 'O2'
            data = self.oot_open_all
        elif axis == 'closed':
            col_names = 'O3', 'O4'
            data = self.oot_closed_all
        else:
            raise ValueError('Unknown axis type')

        filter_col = [col for col in data if col.startswith(col_names[0]) or col.startswith(col_names[1])]
        return data[filter_col] * -1 + 3

    def get_clu_answers(self, axis: AxisType) -> pd.DataFrame:
        """
        Returns a data frame containing the answers of the participants on their trials.

        Each Row represents a participant, each column a question. If a participant did not see a stimulus,
        the entry in this cell is NaN, 1, if the answer was correct or 0, if the answer was wrong.

        **Example**:
              Question  |  O101  |  O102  |  O103  |  O104  | ....
        Participant-ID -|--------|--------|--------|--------| ....
                    18  |   NaN  |     1  |     0  |      1 | ....
                    15  |     1  |   NaN  |   NaN  |      0 | ....

        Here, participant with ID 15 only saw O101,  O104, ...

        **Interpretation**:
        Value 1 (True) is the correct answer, value 0 (False) is an incorrect answer.
        The correctness of an answer is determined by DB-SCAN and the Silhouette-Score.

        :return: Data Frame, containing the answers for T_{CLU}-Questions for the given axis type
        """
        if axis == 'open':
            col_names = 'C1', 'C2'
            data = self.clu_open_all
        elif axis == 'closed':
            col_names = 'C3', 'C4'
            data = self.clu_closed_all
        else:
            raise ValueError('Unknown axis type')

        filter_col = [col for col in data if col.startswith(col_names[0]) or col.startswith(col_names[1])]
        answers = data[filter_col]

        suite_info, descriptor = self.get_suite_info(task='clu', axis=axis)

        translator = pd.DataFrame(descriptor.items(), columns=['Q_ID', 'SVG_ID'])
        n_points = translator.merge(suite_info, left_on=['SVG_ID'], right_on=['id'])[['Q_ID', 'n_cluster_db_silh']]
        n_points['n_cluster_db_silh'] = n_points['n_cluster_db_silh'].apply(lambda x: x if x < 6 else 6)
        answers = (answers - n_points.set_index('Q_ID').T.loc['n_cluster_db_silh']).apply(np.abs) + 1

        answers[~(answers.isnull() | (answers == 1))] = 0

        return answers


    ####################################################################################################
    ####################################################################################################
    ##                                                                                                ##
    ##        Preprocessing of Response Times                                                         ##
    ##                                                                                                ##
    ####################################################################################################
    ####################################################################################################

    def get_rt_cleared_by_accuracy(self, task: TaskType, axis: AxisType) -> pd.DataFrame:
        """
        Returns a data frame containing the response time of the participants on their trials in Task T_{FAR}.

        Dataset is cleared by:
            1. Removed Times with wrong answers

        Entries filtered out by the conditions above are set to NaN.

        **Example**:
              Question  |  D101  |  D102  |  D103  |  D104  | ....
        Participant-ID -|--------|--------|--------|--------| ....
                    18  |  NaN   | 2536.0 | 5634.0 | 3564.0 | ....
                    15  | 1116.0 |   NaN  |   NaN  |   0.0  | ....

        Here, participant with ID 15, did not see D102 and D103 or his/her answer was wrong or to slow.

        :return: Data Frame, containing the filtered response times for T_{FAR}-Questions for the given axis type
        """
        if task == 'nea':
            answers = self.get_nea_answers(axis=axis)
            correct_answers = 2
        elif task == 'far':
            answers = self.get_far_answers(axis=axis)
            correct_answers = 2
        elif task == 'oot':
            answers = self.get_oot_answers(axis=axis)
            correct_answers = 1
        elif task == 'clu':
            answers = self.get_clu_answers(axis=axis)
            correct_answers = 1
        else:
            raise ValueError('Unknown task type')


        if task == 'nea' and axis == 'open':
            data = self.nea_open_all
            time_col_prefix = 'ST01'
            order_col_prefix = 'LO08'
        elif task == 'nea' and axis == 'closed':
            data = self.nea_closed_all
            time_col_prefix = 'ST02'
            order_col_prefix = 'LO03'

        elif task == 'far' and axis == 'open':
            data = self.far_open_all
            time_col_prefix = 'DT01'
            order_col_prefix = 'LO18'
        elif task == 'far' and axis == 'closed':
            data = self.far_closed_all
            time_col_prefix = 'DT02'
            order_col_prefix = 'LO13'

        elif task == 'oot' and axis == 'open':
            data = self.oot_open_all
            time_col_prefix = 'OT01'
            order_col_prefix = 'LO28'
        elif task == 'oot' and axis == 'closed':
            data = self.oot_closed_all
            time_col_prefix = 'OT02'
            order_col_prefix = 'LO23'

        elif task == 'clu' and axis == 'open':
            data = self.clu_open_all
            time_col_prefix = 'CT01'
            order_col_prefix = 'LO38'
        elif task == 'clu' and axis == 'closed':
            data = self.clu_closed_all
            time_col_prefix = 'CT02'
            order_col_prefix = 'LO33'

        else:
            raise ValueError('Unknown axis or task type')


        filter_col = [col for col in data if col.startswith(time_col_prefix)]
        order_time_all = data[filter_col]

        # 1. Remove Times with wrong answers
        # _# Get the Order of questions per participant
        filter_col = [col for col in data if col.startswith(order_col_prefix)]
        order = data[filter_col]

        # _# Map response times to questions
        time_per_task = pd.DataFrame(columns=[])
        for index, row in order.iterrows():
            current = pd.DataFrame(dict(zip(row, order_time_all.loc[index])), index=[index])
            time_per_task = pd.concat([time_per_task, current])

        time_per_task = time_per_task.reindex(sorted(time_per_task.columns), axis=1)

        # _# Remove all response times, where the answers were wrong
        time_per_task = time_per_task[answers == correct_answers]

        return time_per_task


    def get_rt_fully_cleared(self, task: TaskType, axis: AxisType) -> pd.DataFrame:
        """
        Returns a data frame containing the response time of the participants on their trials in Task T_{FAR}.

        Dataset is cleared by:
            1. Removed Times with wrong answers
            2. Removed Times > THRESHOLD

        Entries filtered out by the conditions above are set to NaN.

        **Example**:
              Question  |  D101  |  D102  |  D103  |  D104  | ....
        Participant-ID -|--------|--------|--------|--------| ....
                    18  |  NaN   | 2536.0 | 5634.0 | 3564.0 | ....
                    15  | 1116.0 |   NaN  |   NaN  |   0.0  | ....

        Here, participant with ID 15, did not see D102 and D103 or his/her answer was wrong or to slow.

        :return: Data Frame, containing the filtered response times for T_{FAR}-Questions for the given axis type
        """
        time_per_task = self.get_rt_cleared_by_accuracy(task=task, axis=axis)

        time_per_task[time_per_task > RT_THRESHOLD] = np.nan

        return time_per_task
